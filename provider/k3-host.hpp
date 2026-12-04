#pragma once
#include "k3-files.hpp"
#include <filesystem>

namespace k3::host {
using std::filesystem::path;
std::string attr(const path &);
void put(const path &, const std::string &);
std::string driver(const path &);
path single(const path &);
bool present(const path &);
Fd idle_disk(const path &, const Index &);
void check_mount();
} // namespace k3::host
