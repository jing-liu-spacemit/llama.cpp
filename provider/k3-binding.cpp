#include "k3-host.hpp"

#include <blkid/blkid.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <linux/magic.h>
#include <sys/vfs.h>
#include <sys/ioctl.h>
#include <sys/sysmacros.h>

#include <cstdio>
#include <filesystem>
#include <memory>
#include <regex>

namespace k3::host {
namespace fs = std::filesystem;

std::string attr(const fs::path & p) {
    Fd      f(open(p.c_str(), O_RDONLY | O_CLOEXEC));
    char    buf[4096];
    ssize_t n = read(f.n, buf, sizeof(buf));
    check(n >= 0 && size_t(n) < sizeof(buf), EIO, "read sysfs attribute");
    std::string s(buf, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) {
        s.pop_back();
    }
    return s;
}

void put(const fs::path & p, const std::string & s) {
    Fd   f(open(p.c_str(), O_WRONLY | O_CLOEXEC | O_NOFOLLOW));
    auto n = write(f.n, s.data(), s.size());
    check(n == ssize_t(s.size()), EIO, "write driver attribute");
}

std::string driver(const fs::path & p) {
    std::error_code ec;
    auto            path = fs::read_symlink(p / "driver", ec);
    if (ec == std::errc::no_such_file_or_directory) {
        return {};
    }
    if (ec) {
        throw std::system_error(ec, "read driver");
    }
    return path.filename();
}

fs::path single(const fs::path & p) {
    fs::directory_iterator it(p), end;
    check(it != end, ENODEV, "empty device list");
    auto file = it->path();
    check(++it == end, EBUSY, "multiple devices");
    return file;
}

Fd idle_disk(const fs::path & pci, const Index & i) {
    auto ctrl = single(pci / "nvme");
    check(attr(ctrl / "serial") == i.serial && attr(ctrl / "state") == "live", ENODEV, "kernel controller identity");
    fs::path ns;
    for (const auto & de : fs::directory_iterator(ctrl)) {
        if (!fs::exists(de.path() / "nsid")) {
            continue;
        }
        check(ns.empty(), EBUSY, "multiple namespaces");
        ns = de.path();
    }
    check(!ns.empty() && std::regex_match(ns.filename().string(), std::regex("nvme[0-9]+n1")) &&
              attr(ns / "nsid") == "1" && attr(ns / "wwid") == "eui." + i.eui,
          ENODEV, "kernel namespace identity");
    check(fs::canonical(fs::path("/sys/class/block") / ns.filename()) == fs::canonical(ns) &&
              fs::is_empty(ns / "holders"),
          EBUSY, "stacked or multipath device");
    // O_EXCL fails for mounted, swap, or otherwise claimed block devices,
    // including claims in other mount namespaces. Keep the claim to unbind.
    Fd disk(open((fs::path("/dev") / ns.filename()).c_str(), O_RDONLY | O_EXCL | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC));
    auto st = disk.stat();
    check(S_ISBLK(st.st_mode) &&
              attr(ns / "dev") == std::to_string(major(st.st_rdev)) + ":" + std::to_string(minor(st.st_rdev)),
          ENODEV, "block devno");
    for (const auto & de : fs::directory_iterator(ns)) {
        check(!fs::exists(de.path() / "partition"), EBUSY, "partitioned device");
    }
    uint64_t bytes  = 0;
    int      sector = 0;
    check(ioctl(disk.n, BLKGETSIZE64, &bytes) == 0 && ioctl(disk.n, BLKSSZGET, &sector) == 0 && sector == 512 &&
              bytes >= i.offset + i.bytes,
          ERANGE, "namespace geometry");
    std::unique_ptr<blkid_struct_probe, decltype(&blkid_free_probe)> probe(blkid_new_probe(), blkid_free_probe);
    check(probe && blkid_probe_set_device(probe.get(), disk.n, 0, 0) == 0 &&
              blkid_probe_enable_superblocks(probe.get(), 1) == 0 &&
              blkid_probe_enable_partitions(probe.get(), 1) == 0 && blkid_do_safeprobe(probe.get()) == 1,
          EBUSY, "signature present or probe failed");
    return disk;
}

bool present(const fs::path & p) { return fs::exists(p); }

void check_mount() {
    struct statfs mount{};
    check(statfs("/dev/hugepages", &mount) == 0 && mount.f_type == HUGETLBFS_MAGIC &&
          mount.f_bsize == 2097152, ENODEV, "expected 2 MiB hugetlbfs at /dev/hugepages");
}
} // namespace k3::host
