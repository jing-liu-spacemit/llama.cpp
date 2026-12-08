#include "llama-moe-stream-k3.h"

#include "llama-impl.h"
#include "llama-moe-stream.h"
#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <sys/stat.h>

bool llama_moe_stream_k3::has_index(const std::string & model_path) {
    if (model_path.empty()) {
        return false; // FD and caller-supplied metadata have no companion path
    }
    // Every prepared model has exactly one manifest next to the GGUF, and the runtime
    // accepts only that layout. Probing legacy names would enter K3 mode on a stale
    // sidecar and then fail inside k3_runtime_open.
    const std::string index = model_path + ".k3-tensor.json";
    struct stat st;
    if (stat(index.c_str(), &st) != 0) {
        if (errno != ENOENT) {
            throw std::runtime_error(format("cannot stat %s: %s", index.c_str(), strerror(errno)));
        }
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        throw std::runtime_error(format("expected a regular K3 index file: %s", index.c_str()));
    }
    return true;
}

llama_moe_stream_k3::llama_moe_stream_k3(const std::string & model_path) {
    const int rc = k3_runtime_open(model_path.c_str(), &runtime);
    if (rc != 0 || !runtime) {
        throw std::runtime_error(format("cannot open K3 runtime for %s (status %d)", model_path.c_str(), rc));
    }
}

llama_moe_stream_k3::~llama_moe_stream_k3() {
    for (void * block : blocks) {
        k3_runtime_free(runtime, block);
    }
    k3_runtime_close(runtime);
}

void llama_moe_stream_k3::validate_layer(llama_moe_stream_layer & layer) {
    size_t stride[3];
    if (k3_runtime_layout(runtime, layer.il, stride) != 0 ||
        k3_runtime_experts(runtime, layer.il) != int(layer.n_expert)) {
        throw std::runtime_error(format("missing layout or mismatched expert count for layer %d", layer.il));
    }
    unsigned seen = 0;
    const unsigned expected = (stride[0] ? 1u : 0u) | (stride[1] ? 2u : 0u) | (stride[2] ? 4u : 0u);
    for (const auto & wt : layer.weights) {
        if (wt.file_idx != 0 || wt.role < 0 || wt.role >= 3 || (seen & (1u << wt.role)) ||
                wt.packed_stride != stride[wt.role]) {
            throw std::runtime_error(format("incompatible expert image layout for %s", wt.cache->name));
        }
        seen |= 1u << wt.role;
    }
    if (seen != expected) {
        throw std::runtime_error(format("missing packed weights for layer %d", layer.il));
    }
}

void llama_moe_stream_k3::alloc_bufs(ggml_backend_buffer_type_t buft, ggml_context * ctx,
                                     std::vector<ggml_backend_buffer_ptr> & bufs) {
    if (strcmp(ggml_backend_buft_name(buft), "SPACEMIT") != 0) {
        throw std::runtime_error("packed DMA slots require the SPACEMIT buffer type");
    }
    ggml_backend_buffer_ptr sample(ggml_backend_buft_alloc_buffer(buft, 64));
    if (!sample) {
        throw std::runtime_error("unable to initialize the SPACEMIT buffer interface");
    }
    auto iface = sample->iface;
    iface.free_buffer = nullptr; // the provider owns the underlying allocation
    size_t total = 0;
    for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        const size_t size = ggml_backend_buft_get_alloc_size(buft, t);
        blocks.emplace_back(nullptr);
        void * block = k3_runtime_alloc(runtime, size);
        if (!block) {
            blocks.pop_back();
            throw std::runtime_error(format("unable to allocate %zu DMA bytes for %s", size, t->name));
        }
        blocks.back() = block;
        ggml_backend_buffer_ptr buf(ggml_backend_buffer_init(buft, iface, block, size));
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (ggml_backend_tensor_alloc(buf.get(), t, block) != GGML_STATUS_SUCCESS || t->data != block || !t->extra) {
            throw std::runtime_error(format("unable to initialize packed DMA tensor %s", t->name));
        }
        bufs.emplace_back(std::move(buf));
        total += size;
    }
    LLAMA_LOG_INFO("%s: SPACEMIT direct-DMA cache = %.2f MiB\n", __func__, total / 1024.0 / 1024.0);
}

bool llama_moe_stream_k3::load(const llama_moe_stream_layer & layer, int expert, int slot) {
    void * dest[3] = {};
    size_t size[3] = {};
    for (const auto & wt : layer.weights) {
        size[wt.role] = wt.packed_stride;
        dest[wt.role] = static_cast<uint8_t *>(wt.cache->data) + size_t(slot) * wt.packed_stride;
    }
    // The provider writes packed components into their final DMA slots.
    // Its synchronous return means all NVMe completions are finished.
    return k3_runtime_read(runtime, layer.il, expert, dest, size) == 0;
}
