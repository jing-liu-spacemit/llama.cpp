#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace k3 {
struct Layer {
    uint64_t              offset, stride;
    int                   experts;
    std::array<size_t, 3> sizes;
};

struct Index {
    std::string        bdf, serial, eui, lock, model_sha;
    uint64_t           offset, bytes, model_size, mtime_ns;
    bool               allow_noiommu;
    bool               temporary_noiommu = false;
    unsigned           exclusive_pages = 0;
    bool               cached = false;
    uint64_t           dev = 0, ino = 0, ctime_ns = 0;
    std::vector<Layer> layers;
};

std::string digest(const std::string & bytes);
Index       authorize(const std::string & manifest, const std::string & policy);
}  // namespace k3
