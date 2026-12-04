#pragma once
#include "k3-files.hpp"

namespace k3 {
// Both locks outlive this object, including during open failure.
class Binding {
    const Index & i;
    std::string   pci;
    bool          dirty = false, pages_dirty = false, vfio_dirty = false;
    std::string   old_pages, old_vfio;
  public:
    explicit Binding(const Index & index) : i(index), pci("/sys/bus/pci/devices/" + index.bdf) {}

    Binding(const Binding &) = delete;
    void acquire();
    ~Binding();
};
}  // namespace k3
