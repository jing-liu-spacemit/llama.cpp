#include "k3-files.hpp"

#include <fcntl.h>
#include <linux/fsverity.h>
#include <linux/magic.h>
#include <sys/ioctl.h>
#include <sys/vfs.h>

#include <array>
#include <mutex>
extern "C" {
#include "sha256/sha256.h"
}

namespace k3 {
static constexpr int flags = O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC;

Fd regular(const std::string & path) {
    Fd f(open(path.c_str(), flags));
    check(S_ISREG(f.stat().st_mode), EINVAL, "regular file required");
    return f;
}

Fd trusted(const std::string & path, bool private_file) {
    check(!path.empty() && path.front() == '/', EINVAL, "absolute trusted path required");
    Fd     dir(open("/", flags | O_DIRECTORY));
    size_t pos = 1;
    for (;;) {
        auto st = dir.stat();
        check(st.st_uid == 0 && !(st.st_mode & 0022), EPERM, "untrusted parent directory");
        size_t end  = path.find('/', pos);
        auto   name = path.substr(pos, end - pos);
        check(!name.empty() && name != ".." && name != ".", EINVAL, "invalid path component");
        if (end == path.npos) {
            Fd f(openat(dir.n, name.c_str(), flags));
            st = f.stat();
            check(S_ISREG(st.st_mode) && st.st_uid == 0 && !(st.st_mode & (private_file ? 0077 : 0022)) &&
                      st.st_nlink == 1,
                  EPERM, "not a root-only regular file");
            return f;
        }
        dir = Fd(openat(dir.n, name.c_str(), flags | O_DIRECTORY));
        pos = end + 1;
    }
}

static ssize_t read_at(const Fd & fd, void * p, size_t n, off_t at) {
    ssize_t rc;
    do {
        rc = pread(fd.n, p, n, at);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        throw std::system_error(errno, std::generic_category(), "pread");
    }
    return rc;
}

std::string contents(const Fd & fd, size_t limit) {
    auto n = fd.stat().st_size;
    check(n > 0 && uint64_t(n) <= limit, EFBIG, "JSON size");
    std::string s(size_t(n), '\0');
    size_t      off = 0;
    while (off < s.size()) {
        auto r = read_at(fd, s.data() + off, s.size() - off, off);
        check(r > 0, EIO, "short JSON");
        off += r;
    }
    char c;
    check(read_at(fd, &c, 1, n) == 0, ESTALE, "JSON changed");
    return s;
}

// Only fs-verity measurements are reusable. Never use a mutable inode's stat
// tuple or a user-supplied digest cache as proof of its content.
void verify_model(const Fd & fd, const Index & i) {
    auto st = fd.stat();
    check(st.st_size > 0 && uint64_t(st.st_size) == i.model_size && st.st_mtim.tv_sec >= 0 &&
              uint64_t(st.st_mtim.tv_sec) == i.mtime_ns / 1000000000 &&
              uint64_t(st.st_mtim.tv_nsec) == i.mtime_ns % 1000000000,
          ESTALE, "model metadata");
    struct statfs fs{};
    if (i.cached && st.st_uid == 0 && !(st.st_mode & 0022) && fstatfs(fd.n, &fs) == 0 &&
        (fs.f_type == EXT4_SUPER_MAGIC || fs.f_type == XFS_SUPER_MAGIC || fs.f_type == BTRFS_SUPER_MAGIC) &&
        uint64_t(st.st_dev) == i.dev && uint64_t(st.st_ino) == i.ino && st.st_ctim.tv_sec >= 0 &&
        uint64_t(st.st_ctim.tv_sec) == i.ctime_ns / 1000000000 &&
        uint64_t(st.st_ctim.tv_nsec) == i.ctime_ns % 1000000000) {
        return;
    }
    alignas(fsverity_digest) unsigned char buf[sizeof(fsverity_digest) + 64]{};
    auto *                                 v = reinterpret_cast<fsverity_digest *>(buf);
    v->digest_size                           = 64;
    std::string key;
    if (ioctl(fd.n, FS_IOC_MEASURE_VERITY, v) == 0 && v->digest_size <= 64) {
        key.assign(reinterpret_cast<char *>(buf), sizeof(*v) + v->digest_size);
    }
    static std::mutex                          mutex;
    static std::pair<std::string, std::string> verified;
    if (!key.empty()) {
        std::lock_guard<std::mutex> l(mutex);
        if (verified.first == key && verified.second == i.model_sha) {
            return;
        }
    }
    sha256_t sha;
    sha256_init(&sha);
    std::vector<unsigned char> block(1 << 20);
    off_t                      pos = 0;
    while (pos < st.st_size) {
        auto n = read_at(fd, block.data(), std::min<uint64_t>(block.size(), st.st_size - pos), pos);
        check(n > 0, EIO, "short model");
        sha256_update(&sha, block.data(), n);
        pos += n;
    }
    unsigned char hash[32];
    sha256_final(&sha, hash);
    std::string text;
    for (auto b : hash) {
        text += "0123456789abcdef"[b >> 4];
        text += "0123456789abcdef"[b & 15];
    }
    auto after = fd.stat();
    check(text == i.model_sha && after.st_size == st.st_size && after.st_ctim.tv_sec == st.st_ctim.tv_sec &&
              after.st_ctim.tv_nsec == st.st_ctim.tv_nsec,
          ESTALE, "model hash or concurrent mutation");
    if (!key.empty()) {
        std::lock_guard<std::mutex> l(mutex);
        verified = { key, text };
    }
}
}  // namespace k3
