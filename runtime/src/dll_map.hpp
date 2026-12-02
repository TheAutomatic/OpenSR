// SPDX-License-Identifier: GPL-3.0-or-later
// Where the weights of nvngx_dlss.dll 310.9.16 sit in the player's copy. The maps (k_tensors.inc, rrl_tensors.inc) hold
// file offsets in one copy of that build; another copy of the same build may differ outside the sections (a longer
// signature appended at the end, other resources, another file alignment), so an offset is taken as its section plus
// the distance into it. Whether the weights are the expected ones is still decided by the tensors' SHA-256. A build
// whose sections have another size is searched by content instead (dll_find.cpp).
#pragma once
#include <cstdint>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace osr {

class DllSections {
public:
    // the PE headers at the start of the file (the first 4 KB are enough)
    explicit DllSections(const std::vector<uint8_t>& head) {
        auto u16 = [&](size_t o) {
            if (o > head.size() || head.size() - o < 2) throw bad();
            return uint16_t(head[o] | (uint16_t(head[o + 1]) << 8));
        };
        auto u32 = [&](size_t o) { return uint32_t(u16(o)) | (uint32_t(u16(o + 2)) << 16); };
        if (u16(0) != 0x5A4Du) throw bad();   // "MZ"
        const size_t pe = u32(0x3c);
        if (pe > head.size() || head.size() - pe < 24 || u32(pe) != 0x4550u) throw bad();   // "PE\0\0"
        const size_t nsec = u16(pe + 6);
        const size_t opt_size = u16(pe + 20);
        if (opt_size > head.size() - pe - 24) throw bad();
        const size_t first = pe + 24 + opt_size;
        if (nsec > (head.size() - first) / 40) throw bad();
        sec_.reserve(nsec);
        for (size_t i = 0; i < nsec; ++i) {
            const size_t o = first + 40 * i;
            Sec s{};
            memcpy(s.name, &head[o], 8);
            s.vsize = u32(o + 8), s.rsize = u32(o + 16), s.raw = u32(o + 20), s.ch = u32(o + 36);
            sec_.push_back(s);
        }
    }
    // file ranges [begin, end) of the sections that are not code (where another build keeps its weights)
    std::vector<std::pair<uint64_t, uint64_t>> data_ranges() const {
        std::vector<std::pair<uint64_t, uint64_t>> r;
        for (const Sec& s : sec_)
            if (!(s.ch & 0x20000000) && s.rsize) r.push_back({uint64_t(s.raw), uint64_t(s.raw) + uint64_t(s.rsize)});
        return r;
    }
    // which section of the mapped copy holds the map offset ref (-1: none)
    static int ref_section(uint64_t ref) {
        for (int i = 0; i < int(std::size(kRef)); ++i)
            if (ref >= kRef[i].raw && ref < uint64_t(kRef[i].raw) + kRef[i].rsize) return i;
        return -1;
    }
    // file offset in this copy of the n bytes at ref in the mapped one; a section of another size is another build
    uint64_t map(uint64_t ref, uint64_t n) const {
        for (const Sec& r : kRef) {
            if (ref < r.raw || ref >= uint64_t(r.raw) + r.rsize) continue;
            for (const Sec& s : sec_) {
                if (memcmp(s.name, r.name, 8)) continue;
                if (s.vsize != r.vsize) throw std::runtime_error("nvngx_dlss.dll: not the 310.9.16 build the weights are mapped from (section " + std::string(r.name) + " differs)");
                const uint64_t rel = ref - r.raw;
                if (n > s.rsize || rel > uint64_t(s.rsize) - n) throw std::runtime_error("nvngx_dlss.dll: truncated");
                return uint64_t(s.raw) + rel;
            }
            throw std::runtime_error("nvngx_dlss.dll: no section " + std::string(r.name));
        }
        throw std::runtime_error("nvngx_dlss.dll: offset outside the mapped sections");
    }

private:
    struct Sec {
        char name[9];
        uint32_t vsize, raw, rsize, ch;
    };
    static std::runtime_error bad() { return std::runtime_error("nvngx_dlss.dll: not a PE file"); }
    // the sections of the mapped copy that hold the weights (base64 strings and the LUT in .rdata, RRLite in .data)
    static constexpr Sec kRef[] = {{".rdata", 0x87f20c, 0x128000, 0x87f400, 0}, {".data", 0x2e9ec14, 0x9a7400, 0x2e85800, 0}};
    std::vector<Sec> sec_;
};

}  // namespace osr
