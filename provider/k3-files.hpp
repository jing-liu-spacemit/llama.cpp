#pragma once
#include "k3-index.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <system_error>

namespace k3 {
inline void check(bool ok, int code, const char * msg) {
    if (!ok) {
        throw std::system_error(code, std::generic_category(), msg);
    }
}

struct Fd {
    int n = -1;
    Fd()  = default;

    explicit Fd(int f) : n(f) { check(f >= 0, errno, "open"); }

    ~Fd() {
        if (n >= 0) {
            ::close(n);
        }
    }

    Fd(const Fd &) = delete;

    Fd(Fd && f) noexcept : n(f.n) { f.n = -1; }

    Fd & operator=(Fd && f) noexcept {
        if (n >= 0) {
            ::close(n);
        }
        n   = f.n;
        f.n = -1;
        return *this;
    }

    struct stat stat() const {
        struct stat st{};
        check(fstat(n, &st) == 0, errno, "fstat");
        return st;
    }
};

Fd          regular(const std::string & path);
Fd          trusted(const std::string & path, bool private_file = true);
std::string contents(const Fd & fd, size_t limit);
void        verify_model(const Fd & model, const Index & index);
}  // namespace k3
