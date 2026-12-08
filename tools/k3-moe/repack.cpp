#include "ggml-alloc.h"
#include "ggml-spacemit.h"
#include "ggml.h"
#include "gguf.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <array>
#include <cassert>
#include <climits>
#include <map>
#include <regex>
#include <stdexcept>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#ifdef NDEBUG
#    error assertions required
#endif
using U         = uint64_t;
using T         = ggml_tensor;

struct Spec {
    T * t;
    U   src, step;
};

static void pack_tensors(gguf_context * gg, ggml_context * meta, int fd, U file_size) {
    auto need = [](bool ok, const std::string & why) {
        if (!ok) { throw std::runtime_error(why); }
    };
    auto be = ggml_backend_spacemit_init();
    need(be != nullptr, "SPACEMIT backend unavailable");
    auto bt = ggml_backend_get_default_buffer_type(be);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    auto stride = reinterpret_cast<ggml_backend_spacemit_expert_stride_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_spacemit_expert_stride"));
    need(stride != nullptr, "SPACEMIT has no packed expert layout query");

    std::map<int, std::array<Spec, 3>> layers;
    const std::regex pattern(R"(^blk\.([0-9]+)\.ffn_(gate|up|down|gate_up)_exps\.weight$)");
    U total = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gg); ++i) {
        const std::string name = gguf_get_tensor_name(gg, i);
        std::smatch match;
        if (!std::regex_match(name, match, pattern)) { continue; }
        const int layer = std::stoi(match[1]);
        const int role = match[2] == "down" ? 2 : match[2] == "up" ? 1 : 0;
        auto * t = ggml_get_tensor(meta, name.c_str());
        need(t != nullptr, "missing tensor: " + name);
        const U step = stride(t);
        need(step && step % 512 == 0 && t->ne[2] <= INT_MAX,
             "SPACEMIT cannot export sector-aligned expert slices: " + name + " (" + ggml_type_name(t->type) + ")");
        const U off = gguf_get_tensor_offset(gg, i), data = gguf_get_data_offset(gg);
        const U experts = t->ne[2];
        need(experts > 1 && data <= file_size && off <= file_size - data &&
             ggml_nbytes(t) <= file_size - data - off && experts <= (INT64_MAX - total) / step,
             "bad expert extent: " + name);
        auto & s = layers[layer][role];
        need(!s.t, "duplicate expert role: " + name);
        s = {t, data + off, step};
        total += step * t->ne[2];
    }
    need(!layers.empty(), "no routed expert weights found");
    for (const auto & [l, parts] : layers) {
        const bool fused = parts[0].t && std::strstr(parts[0].t->name, "gate_up_exps");
        need(parts[0].t && parts[2].t && bool(parts[1].t) != fused,
             "incomplete or ambiguous expert tensors at layer " + std::to_string(l));
        for (const auto & s : parts) {
            need(!s.t || s.t->ne[2] == parts[0].t->ne[2], "inconsistent expert count at layer " + std::to_string(l));
        }
    }
    struct statvfs fs;
    need(statvfs(".", &fs) == 0 && fs.f_frsize && total / fs.f_frsize < fs.f_bavail, "not enough staging space");
    FILE *out = fopen("expert.bin.partial", "wbx"), *idx = fopen("index.tsv.partial", "wx");
    need(out && idx, "cannot create image and index");
    need(posix_fallocate(fileno(out), 0, total) == 0, "cannot reserve staging space");
    U off = 0;
    for (const auto & [l, parts] : layers) {
        for (int k = 0; k < 3; ++k) {
            const auto & s = parts[k];
            if (!s.t) { continue; }
            const auto n = s.t->ne[2];
            auto c = ggml_init({ggml_tensor_overhead() * 4, nullptr, true});
            need(c != nullptr, "cannot allocate metadata");
            auto * t = ggml_dup_tensor(c, s.t);
            auto * sample = ggml_new_tensor_3d(c, t->type, t->ne[0], t->ne[1], 2);
            ggml_set_name(t, s.t->name);
            ggml_set_name(sample, s.t->name);
            need(stride(sample) == s.step && ggml_backend_buft_get_alloc_size(bt, t) >= n * s.step &&
                 ggml_backend_buft_get_alloc_size(bt, sample) >= 2 * s.step, "packed allocation mismatch: " + std::string(t->name));
            auto buf = ggml_backend_alloc_ctx_tensors(c, be);
            need(buf && t->extra && sample->extra, "cannot allocate packed tensors: " + std::string(t->name));
            std::vector<char> raw(ggml_nbytes(t));
            need(pread(fd, raw.data(), raw.size(), s.src) == (ssize_t)raw.size(), "short GGUF read: " + std::string(t->name));
            ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
            const size_t row = raw.size() / n;
            std::vector<char> selected(2 * row);
            memcpy(selected.data(), raw.data(), row);
            memcpy(selected.data() + row, raw.data() + (n - 1) * row, row);
            ggml_backend_tensor_set(sample, selected.data(), 0, selected.size());
            const auto * bytes = static_cast<const char *>(t->data);
            const auto * check = static_cast<const char *>(sample->data);
            need(!memcmp(bytes, check, s.step) && !memcmp(bytes + (n - 1) * s.step, check + s.step, s.step),
                 "packed expert slices differ from the backend reference: " + std::string(t->name));
            need(fwrite(bytes, 1, n * s.step, out) == n * s.step &&
                 fprintf(idx, "%d\t%d\t%lu\t%lu\t%ld\t%s\n", l, k, off, s.step, n, ggml_type_name(t->type)) > 0,
                 "cannot write packed tensor: " + std::string(t->name));
            off += n * s.step;
            printf("tensor=%s type=%s stride=%lu experts=%ld\n", t->name, ggml_type_name(t->type), s.step, n);
            ggml_backend_buffer_free(buf);
            ggml_free(c);
        }
    }
    need(off == total, "image length mismatch");
    for (auto f : {out, idx}) {
        need(!fflush(f) && !fsync(fileno(f)) && !fclose(f), "cannot finish packed image");
    }
    need(!link("expert.bin.partial", "expert.bin") && !link("index.tsv.partial", "index.tsv"), "cannot publish staging files");
    unlink("expert.bin.partial");
    unlink("index.tsv.partial");
    ggml_backend_free(be);
    puts("TENSOR_PACK_OK");
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: k3-repack MODEL.gguf (run in an empty output directory)\n");
        return 2;
    }
    setbuf(stdout, nullptr);
    ggml_context * meta;
    auto           gg = gguf_init_from_file(argv[1], { true, &meta });
    assert(gg);
    int         fd = open(argv[1], O_RDONLY);
    struct stat st;
    assert(fd >= 0 && !fstat(fd, &st));
    try {
        pack_tensors(gg, meta, fd, st.st_size);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "k3-repack: %s\n", e.what());
        gguf_free(gg);
        ggml_free(meta);
        close(fd);
        return 1;
    }
    gguf_free(gg);
    ggml_free(meta);
    close(fd);
    return 0;
}
