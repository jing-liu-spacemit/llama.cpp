import unittest
from pathlib import Path
import runpy
import tempfile
import hashlib
import json
import os
import fcntl
import subprocess
import sys
from unittest.mock import patch

TOOL = Path(__file__).with_name('llama-k3-prepare')

class Allocation(unittest.TestCase):
    def test_pending_and_ready_are_both_occupied(self):
        self.assertTrue(TOOL.exists(), 'missing prepare tool')
        k = runpy.run_path(str(TOOL))
        ranges = [(512, 1024), (2048, 3072)]
        self.assertEqual(k['first_fit'](512, 4096, ranges, 1024), 1024)
        self.assertEqual(k['first_fit'](512, 4096, ranges, 1536), None)

    @unittest.skipUnless(os.geteuid() == 0, 'CLI contract requires root')
    def test_cli_register_and_dedicated_contract(self):
        result = subprocess.run([str(TOOL), '--help'], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0)
        for option in ('--register-ssd', '--dedicated', '--force'):
            self.assertIn(option, result.stdout)
        result = subprocess.run([str(TOOL), '-m', '/missing.gguf', '--target', 'auto', '--dedicated'],
                                text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('--dedicated requires --register-ssd', result.stderr)
        result = subprocess.run([sys.executable, str(TOOL), '--register-ssd', '--target', '/dev/null'],
                                text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('explicit whole disk', result.stderr)

class Transaction(unittest.TestCase):
    def setUp(self):
        old_umask = os.umask(0o077)
        self.addCleanup(os.umask, old_umask)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tool = runpy.run_path(str(TOOL))
        self.assertIn('prepare', self.tool)
        self.g = self.tool['prepare'].__globals__
        self.model = self.root / 'model.gguf'
        self.model.write_bytes(b'GGUF-fixture')
        self.disk = self.root / 'ssd'
        self.disk.write_bytes(bytes(8192))
        self.lock = self.root / 'device.lock'
        self.lock.touch(mode=0o600)
        self.dev: dict = dict(serial='FIXTURE', eui='123456789abcdef0', bdf='0000:01:00.0',
                        start=512, end=7680, lock=str(self.lock), allocations=[])
        self.policy = self.root / 'storage.json'
        self.save()
        self.raw = bytes([72])*1536
        self.index = b''.join(f'0\t0\t{k}\t{k*512}\t512\tq4_0\n'.encode() for k in range(3))
        self.opens = []
        def device(dev, write):
            self.opens.append(write)
            return self.disk.open('r+b' if write else 'rb')
        def repack(model, folder):
            (folder/'expert.bin').write_bytes(self.raw if os.pread(model.fileno(), 12, 0) == b'GGUF-fixture' else bytes(len(self.raw)))
            (folder/'index.tsv').write_bytes(self.index)
        self.patch = patch.dict(self.g, POLICY=self.policy, TRUST_ANCHOR=self.root,
                                OWNER=os.getuid(), open_device=device, repack=repack,
                                SHAPE=(1,1), STAGING=self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def save(self):
        self.policy.write_text(json.dumps(dict(version=1, devices=[self.dev])))
        self.policy.chmod(0o600)

    def prepare(self, adopt=False):
        return self.g['prepare'](self.model, 'auto', adopt)

    def test_install_and_reuse(self):
        self.prepare()
        before = self.disk.stat().st_mtime_ns
        self.assertEqual(self.disk.read_bytes(), bytes(512)+self.raw+bytes(6144))
        side = Path(str(self.model)+'.k3.json')
        manifest = json.loads(side.read_text())
        self.assertEqual(manifest['layers'], [dict(offset=0, experts=1, sizes=[512]*3)])
        side.unlink()
        with patch.dict(self.g, repack=None, digest_range=None):
            self.prepare()
        self.assertEqual(self.disk.stat().st_mtime_ns, before)
        self.assertEqual(json.loads(side.read_text()), manifest)

    def test_failed_verify_quarantines_range(self):
        with patch.dict(self.g, verify=lambda *args: (_ for _ in ()).throw(ValueError('bad readback'))):
            with self.assertRaisesRegex(ValueError, 'bad readback'):
                self.prepare()
        a = json.loads(self.policy.read_text())['devices'][0]['allocations']
        self.assertEqual(a[0]['status'], 'pending')
        self.prepare()
        self.assertEqual(json.loads(Path(str(self.model)+'.k3.json').read_text())['image']['offset'], 2048)

    def test_lock_busy(self):
        with self.lock.open() as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.prepare()
        self.assertFalse(self.opens)

    def test_no_record_no_adopt(self):
        with self.assertRaises(ValueError):
            self.prepare(True)
        self.assertNotIn(True, self.opens)

    def test_reservation_publication_failure_leaves_disk_blank(self):
        with patch.dict(self.g, publish=lambda *args: (_ for _ in ()).throw(OSError('fsync failed'))):
            with self.assertRaises(OSError):
                self.prepare()
        self.assertEqual(self.disk.read_bytes(), bytes(8192))

    def test_corrupt_readback_never_publishes_ready(self):
        real_write = os.pwrite
        with patch.object(os, 'pwrite', lambda fd, data, off: real_write(fd, bytes(len(data)), off)):
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                self.prepare()
        self.assertFalse(Path(str(self.model)+'.k3.json').exists())
        self.assertEqual(json.loads(self.policy.read_text())['devices'][0]['allocations'][0]['status'], 'pending')

    def test_policy_permissions_and_selector(self):
        self.policy.chmod(0o644)
        with self.assertRaisesRegex(ValueError, 'untrusted'):
            self.prepare()
        self.policy.chmod(0o600)
        with self.assertRaisesRegex(ValueError, 'authorized'):
            self.g['prepare'](self.model, 'unlisted', False)
        self.assertFalse(self.opens)

    def test_short_or_misaligned_range(self):
        for end in (1024, 3073):
            self.dev['end'] = end
            self.save()
            with self.assertRaises(ValueError):
                self.prepare()
        self.assertFalse(self.opens)

    def test_nonblank_interval_is_not_free(self):
        self.disk.write_bytes(b'X'*8192)
        with self.assertRaisesRegex(ValueError, 'not blank'):
            self.prepare()
        self.assertEqual(self.disk.read_bytes(), b'X'*8192)

    def test_corrupt_legacy_sources_stop_without_writes(self):
        self.legacy()
        self.enroll_fixture()
        for name in ('index.tsv', 'checksums.sha256', 'resident.image'):
            with self.subTest(source=name):
                path = self.root/name
                original = path.read_bytes()
                path.write_bytes(b'!'*len(original))
                with self.assertRaises(ValueError):
                    self.prepare(True)
                path.write_bytes(original)
        self.assertNotIn(True, self.opens)
        self.assertEqual(json.loads(self.policy.read_text())['devices'][0]['allocations'], [])

    def test_ready_layers_cannot_escape_allocation(self):
        self.prepare()
        self.dev = json.loads(self.policy.read_text())['devices'][0]
        self.dev['allocations'][0]['layers'][0]['offset'] = 8192
        self.save()
        with self.assertRaises(ValueError):
            self.prepare()

    def legacy(self):
        self.dev['legacy_dir'] = str(self.root)
        self.save()
        self.disk.write_bytes(bytes(1024)+self.raw+bytes(5632))
        (self.root/'resident.image').write_text('123:1536:1600000:1600001:0000:01:00.0:1024:1536\n')
        (self.root/'index.tsv').write_bytes(self.index)
        (self.root/'checksums.sha256').write_text(''.join(hashlib.sha256(data).hexdigest()+'  '+name+'\n'
            for data,name in [(self.raw,'expert.bin'),(self.index,'index.tsv')]))

    def enroll_fixture(self):
        # Synthetic administrator assertion, never available through the CLI.
        h = lambda data: hashlib.sha256(data).hexdigest()
        self.dev['legacy_enrollment'] = dict(
            basis='admin-attestation', serial=self.dev['serial'], eui=self.dev['eui'], bdf=self.dev['bdf'],
            offset=1024, bytes=len(self.raw), stamp_sha256=h((self.root/'resident.image').read_bytes()),
            model_sha256=h(self.model.read_bytes()), index_sha256=h(self.index), image_sha256=h(self.raw),
            **self.g['identity'](self.model.stat()))
        self.save()

    def test_no_provenance_no_bulk_io_or_publication(self):
        self.legacy()
        policy = self.policy.read_bytes()
        for adopt in (True, False):
            with patch.dict(self.g, repack=None, blocks=None, verify=None, digest_range=None):
                with self.assertRaisesRegex(ValueError, 'missing legacy_enrollment'):
                    self.prepare(adopt)
        self.assertFalse(self.opens)
        self.assertEqual(self.policy.read_bytes(), policy)
        self.assertFalse(Path(str(self.model)+'.k3.json').exists())

    def test_enrolled_adopt_and_reuse_without_bulk_io(self):
        self.legacy()
        self.enroll_fixture()
        before = self.disk.read_bytes()
        with patch.dict(self.g, repack=None, blocks=None, verify=None, digest_range=None):
            self.assertEqual(self.prepare(True), self.prepare())
        self.assertEqual(self.opens, [False, False])
        self.assertEqual(self.disk.read_bytes(), before)
        allocation, = json.loads(self.policy.read_text())['devices'][0]['allocations']
        self.assertEqual(allocation['legacy_basis'], 'admin-attestation')
        self.assertEqual(allocation['model_sha256'], hashlib.sha256(self.model.read_bytes()).hexdigest())

    def test_legacy_receipt_conflicts(self):
        self.legacy()
        self.enroll_fixture()
        rec = self.dev['legacy_enrollment']
        for k in rec:
            with self.subTest(field=k), patch.dict(rec, {k: 'wrong'}):
                self.save()
                with self.assertRaises(ValueError):
                    self.prepare(True)
                self.assertFalse(self.opens)
        self.dev['legacy_model_checksum_entry'] = 'original.gguf'
        self.save()
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            self.prepare(True)

    def test_changed_model_cannot_use_enrollment(self):
        self.legacy()
        self.enroll_fixture()
        self.model.write_bytes(b'GGUF-another')
        with self.assertRaisesRegex(ValueError, 'GGUF identity'):
            self.prepare()
        self.assertFalse(self.opens)

if __name__ == '__main__':
    unittest.main()