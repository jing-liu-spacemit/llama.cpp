#pragma once

#include "ggml-cpp.h"
#include "../provider/k3-runtime.h"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

struct llama_moe_stream_layer;

// The provider owns the DMA memory. The stream joins its workers and destroys
// its ggml buffer wrappers before destroying this object.
struct llama_moe_stream_k3 {
    static bool has_index(const std::string & model_path);
    explicit llama_moe_stream_k3(const std::string & model_path);
    ~llama_moe_stream_k3();
    llama_moe_stream_k3(const llama_moe_stream_k3 &) = delete;
    llama_moe_stream_k3 & operator=(const llama_moe_stream_k3 &) = delete;

    void validate_layer(llama_moe_stream_layer & layer);
    void alloc_bufs(ggml_backend_buffer_type_t buft, ggml_context * ctx, std::vector<ggml_backend_buffer_ptr> & bufs);
    bool load(const llama_moe_stream_layer & layer, int expert, int slot);

private:
    k3_runtime * runtime = nullptr;
    std::vector<void *> blocks;
};
