#include "llama-moe-stream-k3.h"
#include <cassert>
#include <fstream>
#include <stdexcept>
#include <sys/stat.h>

// Test only path selection, not the logger's error-message formatter.
std::string format(const char * fmt, ...) { return fmt; }

int main(int argc, char ** argv) {
    assert(argc == 2);
    std::string model = std::string(argv[1]) + "/model.gguf";
    std::ofstream(model) << "fixture";
    assert(!llama_moe_stream_k3::has_index(model)); // no sidecar: DDR path unchanged
    // A stale legacy sidecar must not select the K3 path: the runtime accepts one layout only.
    for (const char * legacy : { ".k3-raw.json", ".k3.json" }) {
        std::string stale = model + legacy;
        std::ofstream(stale) << "{}";
        assert(!llama_moe_stream_k3::has_index(model));
        assert(remove(stale.c_str()) == 0);
    }
    auto sidecar = model + ".k3-tensor.json";
    std::ofstream(sidecar) << "{}";
    assert(llama_moe_stream_k3::has_index(model)); // validation belongs to runtime_open
    assert(remove(sidecar.c_str()) == 0 && mkdir(sidecar.c_str(), 0700) == 0);
    try { llama_moe_stream_k3::has_index(model); } catch (const std::runtime_error &) { return 0; }
    return 1;
}
