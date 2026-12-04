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
    auto sidecar = model + ".k3.json";
    std::ofstream(sidecar) << "{}";
    assert(llama_moe_stream_k3::has_index(model)); // validation belongs to runtime_open
    assert(remove(sidecar.c_str()) == 0 && mkdir(sidecar.c_str(), 0700) == 0);
    try { llama_moe_stream_k3::has_index(model); } catch (const std::runtime_error &) { return 0; }
    return 1;
}
