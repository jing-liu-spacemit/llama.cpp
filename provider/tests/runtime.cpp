// Run in an unprivileged user namespace and chroot to a fresh fixture.
#include "k3-host.hpp"
#include "k3-io.h"
#include "k3-runtime.h"

#include <cassert>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <fcntl.h>
#include <sys/file.h>
#include <nlohmann/json.hpp>
using nlohmann::json;
static int opens, allocations, writes, fault;
static bool fail, drop_read;
static std::string drv = "nvme", override_name = "(null)", mode = "N", pages = "0";
namespace k3::host {
std::string attr(const path & p) {
    auto n = p.filename();
    if (n == "class") return "0x010802";
    if (n == "driver_override") return override_name;
    if (n == "enable_unsafe_noiommu_mode") return mode;
    if (n == "nr_hugepages" || n == "free_hugepages") return pages;
    assert(n == "surplus_hugepages" || n == "resv_hugepages");
    return "0";
}
void put(const path & p, const std::string & v) {
    auto n = p.filename();
    if (n == "nr_hugepages") pages = v;
    else if (n == "enable_unsafe_noiommu_mode") mode = v;
    else if (n == "driver_override") override_name = v == "\n" ? "(null)" : v;
    else if (n == "unbind") { assert(drv == p.parent_path().filename()); drv.clear(); }
    else { assert(n == "bind" && drv.empty()); drv = p.parent_path().filename(); }
    if (++writes == fault) throw std::system_error(EIO, std::generic_category(), "injected write failure");
}
std::string driver(const path &) { return drv; }
path single(const path &) { return "0000:01:00.0"; }
bool present(const path & p) { return p.filename() == "bind" || drv == "vfio-pci"; }
Fd idle_disk(const path &, const Index &) { return Fd(); }
void check_mount() {}
} // namespace k3::host
static bool restored() {
    return drv == "nvme" && override_name == "(null)" && mode == "N" && pages == "0";
}
int k3_io_open(const char *, const char *, const char *, uint64_t end, k3_io ** out) {
    assert(end == 3584 && drv == "vfio-pci" && mode == "Y" && pages == "4");
    if (fail) {
        return -EIO;
    }
    ++opens;
    *out = reinterpret_cast<k3_io *>(1);
    return 0;
}

void k3_io_close(k3_io *) {
    --opens;
}

int k3_io_read(k3_io *, const uint64_t at[3], void * const dest[3], const size_t sz[3]) {
    // tensor-major: at[k] = image.offset + layer.offset + expert*sizes[k], pos advances by sizes[k]*experts
    assert(at[0] == 1024 && at[1] == 2048 && at[2] == 3072);
    if (drop_read) return -EIO;
    for (int k = 0; k < 3; k++) {
        std::memset(dest[k], k + 1, sz[k]);
    }
    return 0;
}

void * k3_io_alloc(size_t n) {
    void * p = nullptr;
    assert(!posix_memalign(&p, 4096, n));
    ++allocations;
    return p;
}

void k3_io_free(void * p) {
    --allocations;
    free(p);
}

int main(int argc, char ** argv) {
    assert(argc == 2 && chdir(argv[1]) == 0);
    char fixture[] = "root.XXXXXX";
    assert(mkdtemp(fixture) && chroot(fixture) == 0 && chdir("/") == 0);
    umask(0077);
    assert(!mkdir("/etc", 0755) && !mkdir("/etc/llama-k3", 0700));
    std::ofstream("/model") << "abc";
    std::ofstream("/lock").close();
    struct stat st{};
    assert(!stat("/model", &st));
    auto sha   = k3::digest("abc");
    json image = {
        { "id",     "abc"              },
        { "serial", "sn"               },
        { "bdf",    "0000:01:00.0"     },
        { "eui",    "abcdef0123456789" },
        { "offset", 512                },
        { "bytes",  3072               }
    };
    json layers = json::array({
        { { "offset", 0 }, { "sizes", { 512, 512, 512 } }, { "experts", 2 } }
    });
    json m      = {
        { "version", 1                                                                           },
        { "layout",  "spacemit-ime2-tensor-v1"                                                          },
        { "model",
         { { "sha256", sha },
                 { "size", 3 },
                 { "mtime_ns", uint64_t(st.st_mtim.tv_sec) * 1000000000 + st.st_mtim.tv_nsec } } },
        { "image",   image                                                                       },
        { "layers",  layers                                                                      }
    };
    json d           = image;
    d["exclusive_host_2m_pages"] = 4;
    d["allow_noiommu"] = true;
    d["exclusive_host_enable_noiommu"] = true;
    d["lock"]        = "/lock";
    d["start"]       = 512;
    d["end"]         = 3584;
    d["allocations"] = json::array({
        { { "id", "abc" },
         { "offset", 512 },
         { "bytes", 3072 },
         { "status", "ready" },
         { "layout", "spacemit-ime2-tensor-v1" },
         { "layers", layers },
         { "model_sha256", sha } }
    });
    std::ofstream("/model.k3-tensor.json") << m;
    std::ofstream("/etc/llama-k3/storage.json") << json{
        { "version", 1                  },
        { "devices", json::array({ d }) }
    };
    k3_runtime *h = nullptr, *other = nullptr;

    for (int n = 0; n < 3; n++) {
        for (fault = 1; fault <= 5; fault++) {
            writes = 0;
            assert(k3_runtime_open("/model", &h) == -EIO && !h && restored());
        }
        fault = 0;
        fail = true;
        assert(k3_runtime_open("/model", &h) == -EIO && !h && restored());
        fail = false;
        assert(!k3_runtime_open("/model", &h) && opens == 1);
        k3::Fd guard(open("/etc/llama-k3", O_RDONLY | O_DIRECTORY));
        assert(flock(guard.n, LOCK_SH | LOCK_NB) == -1 && errno == EWOULDBLOCK);
        assert(k3_runtime_open("/model", &other) == -EBUSY && !other);
        size_t s[3];
        assert(!k3_runtime_layout(h, 0, s));
        char * p      = (char *) k3_runtime_alloc(h, 1536);
        void * dest[] = { p, p + 512, p + 1024 };
        assert(!k3_runtime_read(h, 0, 1, dest, s) && p[1535] == 3);
        drop_read = true;
        assert(k3_runtime_read(h, 0, 1, dest, s) == -EIO);
        drop_read = false;
        dest[0] = dest[1];
        assert(k3_runtime_read(h, 0, 1, dest, s) < 0);
        dest[0] = p + 1536;
        assert(k3_runtime_read(h, 0, 1, dest, s) < 0);
        if (n % 2) {
            k3_runtime_free(h, p);
        }
        k3_runtime_close(h);
        assert(!opens && !allocations && restored());
    }
    assert(!chmod("/etc/llama-k3/storage.json", 0644));
    assert(k3_runtime_open("/model", &h) < 0 && !h && restored());
}