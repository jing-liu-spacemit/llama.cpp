#include "k3-runtime.h"

#include "k3-binding.hpp"
#include "k3-host.hpp"
#include "k3-io.h"

#include <fcntl.h>
#include <sys/file.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cinttypes>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
using k3::check;

namespace {
std::mutex       lifecycle;
bool             active     = false;
constexpr size_t json_limit = 8u << 20;
}  // namespace

struct k3_runtime {
    const k3::Index             index;
    k3::Fd                      model, global_lock, lock;
    k3::Binding                 binding;
    std::mutex                  api, queue;
    std::condition_variable     changed;
    std::thread                 worker;
    bool                        ready = false, pending = false, stop = false;
    int                         result = 0;
    std::array<uint64_t, 3>    at{};
    std::array<void *, 3>       dest{};
    std::array<size_t, 3>       sizes{};
    std::map<uintptr_t, size_t> blocks;
    uint64_t read_count = 0, read_bytes = 0, read_ns = 0;

    k3_runtime(k3::Index i, k3::Fd fd, k3::Fd guard, k3::Fd lk) :
        index(std::move(i)),
        model(std::move(fd)),
        global_lock(std::move(guard)),
        lock(std::move(lk)),
        binding(index) {}

    void serve() {
        k3_io * io = nullptr;
        int     rc =
            k3_io_open(index.bdf.c_str(), index.serial.c_str(), index.eui.c_str(), index.offset + index.bytes, &io);
        std::unique_lock<std::mutex> g(queue);
        result = rc;
        ready  = true;
        changed.notify_all();
        if (rc) {
            return;
        }
        for (;;) {
            changed.wait(g, [&] { return stop || pending; });
            if (stop) {
                break;
            }
            g.unlock();
            const auto start = std::chrono::steady_clock::now();
            rc = k3_io_read(io, at.data(), dest.data(), sizes.data());
            if (!rc) {
                read_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
                read_bytes += sizes[0] + sizes[1] + sizes[2];
                ++read_count;
            }
            g.lock();
            result  = rc;
            pending = false;
            changed.notify_all();
        }
        g.unlock();
        k3_io_close(io);
    }

    ~k3_runtime() {
        for (auto & b : blocks) {
            k3_io_free(reinterpret_cast<void *>(b.first));
        }
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> g(queue);
                stop = true;
            }
            changed.notify_all();
            worker.join();
        }
        {
            std::fprintf(stderr, "k3 tensor-major SPDK: fills=%" PRIu64 " bytes=%" PRIu64 " read_ms=%.3f\n",
                         read_count, read_bytes, read_ns / 1e6);
        }
    }
};

// Every prepared model has exactly one manifest next to the GGUF.
static std::string k3_manifest(const std::string & path) {
    const std::string manifest = path + ".k3-tensor.json";
    return access(manifest.c_str(), R_OK) == 0 ? manifest : std::string();
}

int k3_runtime_open(const char * path, k3_runtime ** out) {
    if (!out) {
        return -EINVAL;
    }
    *out = nullptr;
    if (!path || !*path) {
        return -EINVAL;
    }
    try {
        std::lock_guard<std::mutex> g(lifecycle);
        if (active) {
            return -EBUSY;
        }
        k3::Fd guard(open("/etc/llama-k3", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (flock(guard.n, LOCK_EX | LOCK_NB)) {
            return -errno;
        }
        auto p      = k3::contents(k3::trusted("/etc/llama-k3/storage.json"), json_limit);
        const auto manifest = k3_manifest(path);
        check(!manifest.empty(), ENOENT, "no K3 model manifest next to the GGUF");
        auto m = k3::contents(k3::regular(manifest), json_limit);
        auto i = k3::authorize(m, p);
        auto fd     = k3::trusted(std::filesystem::absolute(path).lexically_normal().string(), false);
        // No lexical normalization across a symlink or '..' may change the object.
        auto actual = k3::regular(path);
        auto a = actual.stat(), b = fd.stat();
        check(a.st_dev == b.st_dev && a.st_ino == b.st_ino, ESTALE, "model path changed");
        k3::verify_model(fd, i);
        auto lk = k3::trusted(i.lock, false);
        if (flock(lk.n, LOCK_EX | LOCK_NB)) {
            return -errno;
        }
        auto h = std::make_unique<k3_runtime>(std::move(i), std::move(fd), std::move(guard), std::move(lk));
        h->binding.acquire();
        h->worker = std::thread(&k3_runtime::serve, h.get());
        {
            std::unique_lock<std::mutex> q(h->queue);
            h->changed.wait(q, [&] { return h->ready; });
            if (h->result) {
                return h->result;
            }
        }
        *out   = h.release();
        active = true;
        return 0;
    } catch (const std::system_error & e) {
        std::fprintf(stderr, "k3-runtime: %s\n", e.what());
        return -std::max(1, e.code().value());
    } catch (const std::bad_alloc &) {
        return -ENOMEM;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "k3-runtime: %s\n", e.what());
        return -EINVAL;
    } catch (...) {
        return -EIO;
    }
}

int k3_runtime_experts(k3_runtime * h, int layer) {
    return h && layer >= 0 && size_t(layer) < h->index.layers.size() ? h->index.layers[layer].experts : -EINVAL;
}

int k3_runtime_layout(k3_runtime * h, int layer, size_t sizes[3]) {
    if (!h || !sizes || layer < 0 || size_t(layer) >= h->index.layers.size()) {
        return -EINVAL;
    }
    auto & l = h->index.layers[layer];
    std::copy(l.sizes.begin(), l.sizes.end(), sizes);
    return 0;
}

void * k3_runtime_alloc(k3_runtime * h, size_t n) {
    if (!h || !n) {
        return nullptr;
    }
    std::lock_guard<std::mutex> g(h->api);
    auto *                      p = k3_io_alloc(n);
    if (!p) {
        return nullptr;
    }
    try {
        h->blocks.emplace(reinterpret_cast<uintptr_t>(p), n);
        return p;
    } catch (...) {
        k3_io_free(p);
        return nullptr;
    }
}

void k3_runtime_free(k3_runtime * h, void * p) {
    if (!h || !p) {
        return;
    }
    std::lock_guard<std::mutex> g(h->api);
    if (h->blocks.erase(reinterpret_cast<uintptr_t>(p))) {
        k3_io_free(p);
    }
}

int k3_runtime_read(k3_runtime * h, int layer, int expert, void * const dest[3], const size_t sizes[3]) {
    if (!h || !dest || !sizes || layer < 0 || size_t(layer) >= h->index.layers.size()) {
        return -EINVAL;
    }
    auto & l = h->index.layers[layer];
    if (expert < 0 || expert >= l.experts) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> g(h->api);
    std::array<uintptr_t, 3>    addr{};
    for (size_t k = 0; k < 3; k++) {
        auto p = addr[k] = reinterpret_cast<uintptr_t>(dest[k]);
        auto n           = sizes[k];
        if (n == 0 && l.sizes[k] == 0 && !dest[k]) {
            continue;
        }
        auto it          = h->blocks.upper_bound(p);
        if (n != l.sizes[k] || p % 512 || n > UINTPTR_MAX - p || it == h->blocks.begin()) {
            return -EINVAL;
        }
        --it;
        if (n > it->second || p - it->first > it->second - n) {
            return -EINVAL;
        }
        for (size_t j = 0; j < k; j++) {
            if (sizes[j] && p < addr[j] + sizes[j] && addr[j] < p + n) {
                return -EINVAL;
            }
        }
    }
    std::unique_lock<std::mutex> q(h->queue);
    uint64_t pos = h->index.offset + l.offset;
    for (size_t k = 0; k < l.sizes.size(); ++k) {
        h->at[k] = l.sizes[k] ? pos + uint64_t(expert) * l.sizes[k] : 0;
        pos += l.sizes[k] * uint64_t(l.experts);
    }
    std::copy_n(dest, 3, h->dest.begin());
    h->sizes   = l.sizes;
    h->pending = true;
    h->changed.notify_all();
    h->changed.wait(q, [&] { return !h->pending; });
    return h->result;
}

void k3_runtime_close(k3_runtime * h) {
    if (!h) {
        return;
    }
    std::lock_guard<std::mutex> g(lifecycle);
    delete h;
    active = false;
}
namespace k3 {
namespace fs = std::filesystem;
using namespace host;

// Select the 2 MiB pool explicitly (nr_hugepages in /proc selects the default size).
static const fs::path pool = "/sys/kernel/mm/hugepages/hugepages-2048kB";
static const fs::path vfio_mode = "/sys/module/vfio/parameters/enable_unsafe_noiommu_mode";

static void verify_pool_idle() {
    for (const char * name : {"free_hugepages", "resv_hugepages", "surplus_hugepages"}) {
        check(attr(pool / name) == "0", EBUSY, "2 MiB hugepage pool not idle");
    }
}

void Binding::acquire() {
    fs::path p = pci;
    check(driver(p) == "nvme" && attr(p / "driver_override") == "(null)" && attr(p / "class") == "0x010802", EBUSY,
          "unexpected original PCI state");
    const bool isolated = present(p / "iommu_group");
    if (isolated) {
        check(single(p / "iommu_group/devices").filename() == i.bdf, EPERM, "shared IOMMU group");
    } else {
        check(i.allow_noiommu && geteuid() == 0, EPERM, "no-IOMMU not authorized");
        check(!i.exclusive_pages || i.temporary_noiommu, EPERM, "temporary global no-IOMMU not authorized");
        old_vfio = attr(vfio_mode);
        check(old_vfio == (i.exclusive_pages ? "N" : "Y"), EPERM, "unexpected no-IOMMU baseline");
    }
    check(present("/sys/bus/pci/drivers/vfio-pci/bind"), ENODEV, "vfio-pci not loaded");
    auto claim = idle_disk(p, i);
    if (i.exclusive_pages) {
        check(geteuid() == 0, EPERM, "exclusive host management requires root");
        check_mount();
        old_pages = attr(pool / "nr_hugepages");
        check(old_pages == "0", EBUSY, "exclusive host requires an empty hugepage pool");
        verify_pool_idle();
        pages_dirty = true; // even a failed/short write can have changed the kernel state
        auto target = std::to_string(i.exclusive_pages);
        put(pool / "nr_hugepages", target);
        check(attr(pool / "nr_hugepages") == target && attr(pool / "free_hugepages") == target,
              ENOMEM, "incomplete hugepage reservation");
        if (!isolated) {
            vfio_dirty = true;
            put(vfio_mode, "Y");
            check(attr(vfio_mode) == "Y", EIO, "failed to set authorized no-IOMMU mode");
        }
    }
    dirty      = true;
    put(p / "driver_override", "vfio-pci\n");
    put("/sys/bus/pci/drivers/nvme/unbind", i.bdf);
    put("/sys/bus/pci/drivers/vfio-pci/bind", i.bdf);
    check(driver(p) == "vfio-pci", ENODEV, "vfio-pci bind");
    if (!present(p / "iommu_group")) {
        throw std::runtime_error("missing VFIO group");
    }
    check(single(p / "iommu_group/devices").filename() == i.bdf, EPERM, "shared VFIO group");
}

Binding::~Binding() {
    bool failed = false;
    auto restore = [&](const char * resource, auto fn) {
        try {
            fn();
        } catch (const std::exception & e) {
            failed = true;
            std::fprintf(stderr, "k3-runtime: %s restore %s: %s; operator intervention required\n",
                         i.bdf.c_str(), resource, e.what());
        }
    };
    if (dirty) {
        restore("driver", [&] {
            fs::path p = pci;
            auto d = driver(p);
            check(d.empty() || d == "nvme" || d == "vfio-pci", EBUSY, "unexpected driver during restore");
            if (d == "vfio-pci") {
                put("/sys/bus/pci/drivers/vfio-pci/unbind", i.bdf);
            }
            put(p / "driver_override", "\n");
            if (driver(p).empty()) {
                put("/sys/bus/pci/drivers/nvme/bind", i.bdf);
            }
            check(driver(p) == "nvme" && attr(p / "driver_override") == "(null)", EIO, "driver not restored");
            // The driver link appears before async namespace scanning and udev complete.
            // Recheck identity and availability before exposing the locks to a reload.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            for (;;) {
                try {
                    auto claim = idle_disk(p, i);
                    break;
                } catch (const std::exception &) {
                    if (std::chrono::steady_clock::now() >= deadline) throw;
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            }
        });
    }
    if (vfio_dirty) {
        restore("VFIO mode", [&] {
            put(vfio_mode, old_vfio);
            check(attr(vfio_mode) == old_vfio, EIO, "VFIO mode not restored");
        });
    }
    if (pages_dirty) {
        restore("hugepages", [&] {
            put(pool / "nr_hugepages", old_pages);
            check(attr(pool / "nr_hugepages") == old_pages, EBUSY, "hugepage reservation not released");
            verify_pool_idle();
        });
    }
    if (failed) {
        std::terminate(); // void close: never report a clean unload
    }
}
}  // namespace k3
