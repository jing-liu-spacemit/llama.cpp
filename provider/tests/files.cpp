#include "k3-files.hpp"

#include <fcntl.h>

#include <cassert>

int main(int argc, char ** argv) {
    assert(argc == 2);
    auto        fd = k3::regular(argv[1]);
    struct stat st = fd.stat();
    k3::Index   i{};
    i.model_size = 3;
    i.mtime_ns   = uint64_t(st.st_mtim.tv_sec) * 1000000000 + st.st_mtim.tv_nsec;
    i.model_sha  = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    k3::verify_model(fd, i);
    i.model_sha[0] = 'f';
    try {
        k3::verify_model(fd, i);
    } catch (...) {
        return 0;
    }
    return 1;
}
