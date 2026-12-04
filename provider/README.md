# Native K3 model lifecycle (Linux)

The native `k3-runtime.h` API uses the v1 `llama-k3-prepare` allocation and GGUF
sidecar (`tools/k3-moe/PREPARE.md`), **not** the legacy environment below.
Build with `LLAMA_K3_SPDK=ON`, `GGML_SPACEMIT=ON`, `GGML_BACKEND_DL=OFF`,
libblkid development headers and the target's static SPDK/DPDK stack. Install
only trusted binaries, libraries and models in root-controlled directories.
Load the prepared model by path. No per-run provider variables are needed.

The existing `/etc/llama-k3` directory inode and the existing allocation device
lock are locked exclusively, nonblocking, in that order until restore finishes.
Do not replace either inode. Use the same locks in all tools, including other
launchers on other devices; the legacy launcher alone does not coordinate global
settings. Locks are advisory: they cannot establish exclusive ownership of a
shared machine. Do not run unmanaged hugepage/VFIO users alongside this mode.

* Default: do not write global settings. Provide a dedicated idle, identified
  NVMe namespace, original driver `nvme`, empty override, preloaded `vfio-pci`,
  a singleton hardware IOMMU group, and sufficient free 2 MiB hugepages mounted
  at `/dev/hugepages`. The service needs privileges for binding, VFIO and DMA
  (including adequate memlock). A real board build and its SPACEMIT backend are
  required; mock success is not real I/O or inference evidence.
* Exclusive **host** only: add `"exclusive_host_2m_pages": 2192` to the selected
  device in root-private `storage.json` (example count, not an inferred budget).
  Size for all DMA slots and SPDK overhead, leaving DDR for normal weights, KV,
  OS and compute. Managed mode requires root, a zero/idle 2 MiB pool and a
  matching hugetlbfs mount. Partial reservation is a load error, not a fallback.
* Without hardware IOMMU, `allow_noiommu: true` alone only permits use of a
  pre-provisioned unsafe mode; it does not authorize switching it on. A dedicated
  trusted host must **also** opt into `exclusive_host_enable_noiommu: true` and
  the managed pool for a temporary switch from N. Never configure this on a
  shared host: DMA is not confined, even with exclusive locks. If hardware
  isolation exists, a shared group is rejected, not downgraded.

The binding transaction snapshots accepted baselines before writes. Clean close
and recoverable load failures release owned DMA/worker resources before restoring
and checking driver, override, VFIO mode and pool. Do not fork, abandon a model,
replace the policy directory or unload the library underneath a live model.
There is no external supervisor or persistent recovery journal. Fatal signals,
`_exit`, power loss, lost DMA completions, detach failure or a killed child process
can bypass destructors. A new process gaining a lock does not mean the machine
was restored. Stop service and inspect the device, VFIO and pool offline; do not
blindly reset global resources or retry. Restart the process to open another SPDK-backed model after unloading. Multiple requests may share one loaded model. The worker releases DPDK memory before restoring the hugepage pool.

Hardware-free: `bash provider/tests/check-native` from the repository root.
The fixture uses an unprivileged user namespace and its own private chroot;
it does not require host root or access host sysfs or block devices.
