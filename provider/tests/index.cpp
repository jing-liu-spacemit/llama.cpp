#include "k3-index.hpp"

#include <cassert>
#include <nlohmann/json.hpp>
using nlohmann::json;

#include <fstream>
#include <sstream>
static std::string text(const char * path) {
    std::ifstream file(path);
    assert(file);
    std::ostringstream out;
    out << file.rdbuf();
    return out.str();
}
int main(int argc, char **argv) {
    if (argc == 3) {
        auto i = k3::authorize(text(argv[1]), text(argv[2]));
        assert(i.layers.size() == 1 && i.layers[0].stride == 1536);
        return 0;
    }
    assert(argc == 1);
    const std::string model(64, 'a');
    json              m = {
        { "version", 1                                                                                      },
        { "layout",  "spacemit-ime2-tensor-v1"                                                                     },
        { "model",   { { "sha256", model }, { "size", 42 }, { "mtime_ns", 7 } }                             },
        { "image",
         { { "id", "test" },
                         { "offset", 512 },
                         { "bytes", 3072 },
                         { "bdf", "0000:01:00.0" },
                         { "serial", "SN" },
                         { "eui", "0123456789abcdef" } }                                                    },
        { "layers",  json::array({ { { "offset", 0 }, { "experts", 2 }, { "sizes", { 512, 512, 512 } } } }) }
    };
    auto policy = [&](const std::string & s) {
        json a = {
            { "id",              "test"        },
            { "offset",          512           },
            { "bytes",           3072          },
            { "status",          "ready"       },
            { "layout",          "spacemit-ime2-tensor-v1" },
            { "model_sha256",    model         },
            { "manifest_sha256", k3::digest(s) }
        };
        json d = {
            { "serial",      "SN"               },
            { "eui",         "0123456789abcdef" },
            { "bdf",         "0000:01:00.0"     },
            { "start",       0                  },
            { "end",         3584               },
            { "lock",        "/run/k3/dev.lock" },
            { "allocations", json::array({ a }) }
        };
        return json{
            { "version", 1                  },
            { "devices", json::array({ d }) }
        };
    };
    auto s = m.dump();
    auto p = policy(s);
    auto i = k3::authorize(s, p.dump());
    assert(i.layers.at(0).stride == 1536 && i.offset == 512);
    auto denied = [](auto fn) {
        try {
            fn();
        } catch (...) {
            return;
        }
        std::abort();
    };
    denied([&] { k3::authorize(s + " ", p.dump()); });
    for (auto n : { json(-1), json(0), json(2.5), json(UINT64_MAX) }) {
        auto bad                    = m;
        bad["layers"][0]["experts"] = n;
        auto b                      = bad.dump();
        denied([&] { k3::authorize(b, policy(b).dump()); });
    }
    for (auto path : { "/layers/0/offset", "/image/bytes", "/layers/0/sizes/1" }) {
        auto bad                      = m;
        bad[json::json_pointer(path)] = 513;
        auto b                        = bad.dump();
        denied([&] { k3::authorize(b, policy(b).dump()); });
    }
    auto & d = p["devices"][0];
    d["exclusive_host_2m_pages"] = 0;
    denied([&] { k3::authorize(s, p.dump()); });
    d["exclusive_host_2m_pages"] = 4;
    d["exclusive_host_enable_noiommu"] = true;
    denied([&] { k3::authorize(s, p.dump()); });
    d["allow_noiommu"] = true;
    assert(k3::authorize(s, p.dump()).temporary_noiommu);
    d.erase("exclusive_host_2m_pages");
    denied([&] { k3::authorize(s, p.dump()); });
    d.erase("exclusive_host_enable_noiommu");
    d["allocations"].push_back(d["allocations"][0]);
    denied([&] { k3::authorize(s, p.dump()); });
    p                                           = policy(s);
    p["devices"][0]["allocations"][0]["status"] = "pending";
    denied([&] { k3::authorize(s, p.dump()); });
    auto dup = "{\"version\":1," + s.substr(1);
    denied([&] { k3::authorize(dup, policy(dup).dump()); });
}
