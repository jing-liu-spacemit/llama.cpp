#include "k3-index.hpp"

#include <algorithm>
#include <climits>
#include <nlohmann/json.hpp>
#include <regex>
#include <set>
#include <stdexcept>
extern "C" {
#include "sha256/sha256.h"
}

namespace k3 {
using J = nlohmann::json;

static void need(bool ok) {
    if (!ok) {
        throw std::invalid_argument("invalid K3 manifest or storage authorization");
    }
}

static J parse(const std::string & s) {
    std::vector<std::set<std::string>> keys;
    return J::parse(s, [&](int depth, J::parse_event_t event, J & v) {
        need(depth < 32);
        if (event == J::parse_event_t::object_start) {
            keys.emplace_back();
        }
        if (event == J::parse_event_t::key) {
            need(keys.back().insert(v.get<std::string>()).second);
        }
        if (event == J::parse_event_t::object_end) {
            keys.pop_back();
        }
        return true;
    });
}

static uint64_t number(const J & v) {
    need(v.is_number_unsigned());
    return v.get<uint64_t>();
}

static uint64_t aligned(const J & v) {
    auto n = number(v);
    need(n % 512 == 0);
    return n;
}

static bool hex(const std::string & v, size_t n) {
    return v.size() == n && v.find_first_not_of("0123456789abcdef") == v.npos;
}

std::string digest(const std::string & s) {
    unsigned char b[32];
    sha256_hash(b, reinterpret_cast<const unsigned char *>(s.data()), s.size());
    std::string out;
    for (auto c : b) {
        out += "0123456789abcdef"[c >> 4];
        out += "0123456789abcdef"[c & 15];
    }
    return out;
}

Index authorize(const std::string & manifest, const std::string & policy) {
    auto m = parse(manifest), p = parse(policy);
    const auto layout = m.at("layout").get<std::string>();
    need(number(m.at("version")) == 1 && number(p.at("version")) == 1 && layout == "spacemit-ime2-tensor-v1");
    Index i{};
    auto &model = m.at("model"), &im = m.at("image"), &ls = m.at("layers");
    i.model_sha  = model.at("sha256").get<std::string>();
    i.model_size = number(model.at("size"));
    i.mtime_ns   = number(model.at("mtime_ns"));
    need(i.model_size && hex(i.model_sha, 64));
    i.offset = aligned(im.at("offset"));
    i.bytes  = aligned(im.at("bytes"));
    need(i.bytes && i.bytes <= UINT64_MAX - i.offset);
    uint64_t pos = 0;
    need(ls.is_array() && !ls.empty() && ls.size() <= INT_MAX);
    for (auto & v : ls) {
        Layer l{};
        l.offset  = aligned(v.at("offset"));
        auto   e  = number(v.at("experts"));
        auto & sz = v.at("sizes");
        need(l.offset == pos && e <= INT_MAX && sz.is_array() && sz.size() == 3);
        l.experts = int(e);
        for (size_t k = 0; k < 3; k++) {
            auto n = aligned(sz.at(k));
            need(n <= SIZE_MAX && n <= i.bytes - l.stride);
            l.sizes[k] = size_t(n);
            l.stride += n;
        }
        need(e > 1 ? (l.sizes[0] && l.sizes[2]) : l.stride == 0);
        need(!e || (l.stride && e <= (i.bytes - pos) / l.stride));
        pos += e * l.stride;
        i.layers.push_back(l);
    }
    need(pos == i.bytes && p.at("devices").is_array());
    auto                  manifest_sha = digest(manifest);
    std::set<std::string> bdfs, euis, locks;
    bool                  found = false;
    for (auto & d : p.at("devices")) {
        auto bdf = d.at("bdf").get<std::string>(), eui = d.at("eui").get<std::string>(),
             lock = d.at("lock").get<std::string>();
        need(bdfs.insert(bdf).second && euis.insert(eui).second && locks.insert(lock).second);
        if (d.at("bdf") != im.at("bdf") || d.at("eui") != im.at("eui") || d.at("serial") != im.at("serial")) {
            continue;
        }
        i.bdf    = bdf;
        i.serial = d.at("serial").get<std::string>();
        i.eui    = eui;
        i.lock   = lock;
        need(std::regex_match(bdf, std::regex("[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\\.[0-7]")) && hex(eui, 16) &&
             eui != "0000000000000000");
        need(!i.serial.empty() && i.serial.size() <= 20 && i.serial.back() != ' ' &&
             std::all_of(i.serial.begin(), i.serial.end(), [](unsigned char c) { return c >= 32 && c <= 126; }));
        need(!lock.empty() && lock[0] == '/' && lock.find('\0') == lock.npos);
        i.allow_noiommu = d.value("allow_noiommu", false);
        if (d.contains("exclusive_host_2m_pages")) {
            auto pages = number(d.at("exclusive_host_2m_pages"));
            need(pages > 0 && pages <= 8192);
            i.exclusive_pages = unsigned(pages);
        }
        i.temporary_noiommu = d.value("exclusive_host_enable_noiommu", false);
        need(!i.temporary_noiommu || (i.allow_noiommu && i.exclusive_pages));
        auto start = aligned(d.at("start")), end = aligned(d.at("end"));
        need(start < end && d.at("allocations").is_array());
        std::set<std::string>                      ids;
        std::vector<std::pair<uint64_t, uint64_t>> intervals;
        for (auto & a : d.at("allocations")) {
            auto id  = a.at("id").get<std::string>();
            auto off = aligned(a.at("offset")), bytes = aligned(a.at("bytes"));
            need(!id.empty() && ids.insert(id).second && off >= start && off < end && bytes && bytes <= end - off);
            intervals.emplace_back(off, off + bytes);
            if (id != im.at("id")) {
                continue;
            }
            need(!found && a.at("status") == "ready" && off == i.offset && bytes == i.bytes &&
                 a.at("model_sha256") == i.model_sha && a.at("layout") == layout);
            // Prepared allocations authenticate the layout directly. Alternatively,
            // a trusted producer can pin the digest of the complete sidecar.
            need(a.contains("layers") || a.contains("manifest_sha256"));
            if (a.contains("layers")) {
                need(a.at("layers") == ls);
            }
            if (a.contains("manifest_sha256")) {
                need(a.at("manifest_sha256") == manifest_sha);
            }
            if (a.contains("model_dev") && a.contains("model_ino") && a.contains("model_ctime_ns") &&
                a.contains("model_size") && a.contains("model_mtime_ns")) {
                i.cached   = number(a.at("model_size")) == i.model_size && number(a.at("model_mtime_ns")) == i.mtime_ns;
                i.dev      = number(a.at("model_dev"));
                i.ino      = number(a.at("model_ino"));
                i.ctime_ns = number(a.at("model_ctime_ns"));
            }
            found = true;
        }
        std::sort(intervals.begin(), intervals.end());
        for (size_t k = 1; k < intervals.size(); k++) {
            need(intervals[k - 1].second <= intervals[k].first);
        }
    }
    need(found);
    return i;
}
}  // namespace k3
