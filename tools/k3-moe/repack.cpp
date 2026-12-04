#include "ggml-alloc.h"
#include "ggml-spacemit.h"
#include "ggml.h"
#include "gguf.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <cassert>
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
constexpr int L = 48, E = 128;
constexpr U   cap[] = { 7077888, 7077888, (21ull << 20) - 14155776 };

struct Spec {
    T * t;
    U   src, step;
};

static Spec specs[L][3];

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: k3-repack MODEL.gguf (run in an empty output directory)\n");
        return 2;
    }
    setbuf(stdout, nullptr);
    const char *   model = argv[1];
    ggml_context * meta;
    auto           gg = gguf_init_from_file(model, { true, &meta });
    assert(gg);
    int         fd = open(model, O_RDONLY);
    struct stat st;
    assert(fd >= 0 && !fstat(fd, &st));
    auto be = ggml_backend_spacemit_init();
    assert(be);
    auto         bt      = ggml_backend_get_default_buffer_type(be);
    const char * p[]     = { "gate", "up", "down" };
    U            total   = 0;
    int          tensors = 0;
    for (int i = 0; i < gguf_get_n_tensors(gg); i++) {
        if (strstr(gguf_get_tensor_name(gg, i), "_exps.weight")) {
            tensors++;
        }
    }
    assert(tensors == L * 3);
    for (int l = 0; l < L; l++) {
        for (int k = 0; k < 3; k++) {
            char name[96];
            snprintf(name, sizeof name, "blk.%d.ffn_%s_exps.weight", l, p[k]);
            auto t = ggml_get_tensor(meta, name);
            assert(t && t->ne[0] == (k == 2 ? 768 : 2048) && t->ne[1] == (k == 2 ? 2048 : 768) && t->ne[2] == E &&
                   t->ne[3] == 1);
            assert(t->type == GGML_TYPE_Q4_0 ||
                   (k == 2 && t->type == GGML_TYPE_Q4_1));  // ime.cpp:get_repacked_block_type_size (IME2 32x256)
            U step = t->ne[1] * (t->ne[0] / ggml_blck_size(GGML_TYPE_Q4_0)) *
                     (ggml_type_size(GGML_TYPE_Q4_0) + (t->type == GGML_TYPE_Q4_1));
            assert(step * 8 <= cap[k] && step % 512 == 0);
            U src = gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, gguf_find_tensor(gg, name));
            assert(src + ggml_nbytes(t) <= (U) st.st_size);
            specs[l][k] = { t, src, step };
            total += E * step;
        }
    }
    struct statvfs fs;
    assert(!statvfs(".", &fs));
    U avail = U(fs.f_bavail) * fs.f_frsize;
    printf("backend=%s bytes=%lu available=%lu\n", ggml_backend_name(be), total, avail);
    assert(avail > total + (1ull << 30));
    assert(access("expert.bin", F_OK) && access("index.tsv", F_OK));
    FILE *out = fopen("expert.bin.partial", "wbx"), *idx = fopen("index.tsv.partial", "wx");
    assert(out && idx);
    assert(!posix_fallocate(fileno(out), 0, total));
    U off = 0;
    for (int l = 0; l < L; l++) {
        auto c = ggml_init({ 1 << 20, nullptr, true });
        assert(c);
        T * w[3], *cmp[3];
        int id = (l * 37 + 127) % 128;
        for (int k = 0; k < 3; k++) {
            auto t = specs[l][k].t;
            w[k]   = ggml_dup_tensor(c, t);
            cmp[k] = ggml_new_tensor_3d(c, t->type, t->ne[0], t->ne[1], 8);
            for (auto q : { w[k], cmp[k] }) {
                ggml_set_name(q, t->name);
            }
            assert(ggml_backend_buft_get_alloc_size(bt, cmp[k]) <= cap[k]);
        }
        auto buf = ggml_backend_alloc_ctx_tensors(c, be);
        assert(buf);
        for (int k = 0; k < 3; k++) {
            auto              s = specs[l][k];
            std::vector<char> raw(ggml_nbytes(w[k]));
            assert(pread(fd, raw.data(), raw.size(), s.src) == (ssize_t) raw.size());
            ggml_backend_tensor_set(w[k], raw.data(), 0, raw.size());
            assert(w[k]->extra && s.step * E <= ggml_backend_buft_get_alloc_size(bt, w[k]));
            size_t            row = raw.size() / E;
            std::vector<char> sel(row * 8);
            for (int j = 0; j < 8; j++) {
                memcpy(sel.data() + j * row, raw.data() + ((id + 17 * j) % E) * row, row);
            }
            ggml_backend_tensor_set(cmp[k], sel.data(), 0, sel.size());
            assert(cmp[k]->extra);
            for (int j = 0; j < 8; j++) {
                assert(!memcmp((char *) cmp[k]->data + j * s.step, (char *) w[k]->data + ((id + 17 * j) % E) * s.step,
                               s.step));
            }
        }
        U begin = off;
        for (int e = 0; e < E; e++) {
            for (int k = 0; k < 3; k++) {
                auto s = specs[l][k];
                assert(fwrite((char *) w[k]->data + e * s.step, 1, s.step, out) == s.step);
                assert(fprintf(idx, "%d\t%d\t%d\t%lu\t%lu\t%s\n", l, e, k, off, s.step, ggml_type_name(w[k]->type)) >
                       0);
                off += s.step;
            }
        }
        assert(ftello(out) == (off_t) off);
        printf("layer=%d begin=%lu end=%lu bytes=%lu down=%s stride=%lu,%lu,%lu compact_check=8x3\n", l, begin, off,
               off - begin, ggml_type_name(w[2]->type), specs[l][0].step, specs[l][1].step, specs[l][2].step);
        ggml_backend_buffer_free(buf);
        ggml_free(c);
    }
    assert(off == total);
    for (auto f : { out, idx }) {
        assert(!fflush(f) && !fsync(fileno(f)) && !fclose(f));
    }
    assert(!link("expert.bin.partial", "expert.bin") && !link("index.tsv.partial", "index.tsv"));
    unlink("expert.bin.partial");
    unlink("index.tsv.partial");
    ggml_backend_free(be);
    gguf_free(gg);
    ggml_free(meta);
    close(fd);
    puts("PACK_OK");
}
