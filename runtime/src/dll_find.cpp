// SPDX-License-Identifier: GPL-3.0-or-later
// Another build of nvngx_dlss.dll 310.9.16 holds the same weights at other places. Each mapped item has a print
// (dll_prints.inc, tools/sr_rt_prints.py): a 16-bit filter value of its first 8 bytes, a hash of its first 16 and 128
// bits of the SHA-256 of all of it. One pass over the file's non-code sections finds where the first-16-byte hashes
// occur; an item is placed where its SHA-256 matches. Items whose start is too common to tell (or under 16 bytes) take
// the distance of their nearest placed neighbour in the mapped copy (a build keeps the order of its data), again
// checked by their SHA-256. The loaders still check every preset's digest.
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef NTDDI_VERSION
#define NTDDI_VERSION 0x0A000004
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>

#include "dll_find.hpp"
#include "dll_map.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace osr {
namespace {

struct KTensor {
    const char* name;
    int64_t shape[4];
    int rank;
    uint32_t file_offset;
};
struct RrlSlot {
    uint16_t slot;
    uint32_t count;
    uint32_t file_offset;
};
struct Print {
    uint16_t f;
    uint64_t h16, s0, s1;
};
#include "k_tensors.inc"
#include "rrl_tensors.inc"
#include "dll_prints.inc"

struct Item {
    uint64_t ref;
    uint32_t len;
    const Print* p;
};

std::vector<Item> items() {
    std::vector<Item> v;
    for (size_t i = 0; i < std::size(kTensors); ++i) {
        int64_t n = 1;
        for (int j = 0; j < kTensors[i].rank; ++j) n *= kTensors[i].shape[j];
        v.push_back({kTensors[i].file_offset, uint32_t(4 * ((2 * n + 2) / 3)), &kPrintK[i]});
    }
    for (size_t i = 0; i < std::size(kRrlL); ++i) v.push_back({kRrlL[i].file_offset, 2 * kRrlL[i].count, &kPrintL[i]});
    for (size_t i = 0; i < std::size(kRrlM); ++i) v.push_back({kRrlM[i].file_offset, 2 * kRrlM[i].count, &kPrintM[i]});
    v.push_back({kRrlNoiseLut, 4096, &kPrintLut[0]});
    return v;
}
static_assert(std::size(kPrintK) == std::size(kTensors) && std::size(kPrintL) == std::size(kRrlL) && std::size(kPrintM) == std::size(kRrlM));

uint64_t fmix(uint64_t k) {
    k ^= k >> 33, k *= 0xff51afd7ed558ccdull, k ^= k >> 33, k *= 0xc4ceb9fe1a85ec53ull;
    return k ^ (k >> 33);
}
uint64_t ld(const uint8_t* p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

// the item is at `at` (under 16 bytes: it fits; those are checked by the preset's digest)
bool holds(const std::vector<uint8_t>& d, uint64_t at, const Item& it) {
    if (at > d.size() || d.size() - at < it.len) return false;
    if (it.len < 16) return true;
    uint8_t h[32];
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, PUCHAR(d.data() + at), it.len, h, 32)) return false;
    return ld(h) == it.p->s0 && ld(h + 8) == it.p->s1;
}

constexpr size_t kCap = 16;   // more places than this for one start: left to the neighbours

std::vector<uint64_t> search(const std::vector<uint8_t>& d, const std::vector<Item>& it) {
    std::vector<uint64_t> bits(1024);
    std::vector<std::pair<uint64_t, uint32_t>> keys;
    for (uint32_t i = 0; i < it.size(); ++i)
        if (it[i].len >= 16) bits[it[i].p->f >> 6] |= 1ull << (it[i].p->f & 63), keys.push_back({it[i].p->h16, i});
    std::sort(keys.begin(), keys.end());

    // pieces of 4 MB of the non-code sections, on up to 4 threads; each start position read once
    struct Piece { uint64_t a, b; };
    std::vector<Piece> pieces;
    for (auto [a, b] : DllSections(d).data_ranges()) {
        b = std::min<uint64_t>(b, d.size());
        for (uint64_t p = a; p + 16 <= b; p += 4u << 20) pieces.push_back({p, std::min<uint64_t>(p + (4u << 20), b - 15)});
    }
    std::vector<std::vector<std::pair<uint32_t, uint64_t>>> found(pieces.size());
    std::atomic<size_t> next{0};
    auto run = [&] {
        for (size_t k; (k = next++) < pieces.size();) {
            const uint8_t* base = d.data();
            for (uint64_t p = pieces[k].a; p < pieces[k].b; ++p) {
                const uint64_t v = ld(base + p);
                const uint32_t f = uint32_t((v * 0x9E3779B97F4A7C15ull) >> 48);
                if (!(bits[f >> 6] >> (f & 63) & 1)) continue;
                const uint64_t h = fmix(fmix(v) + ld(base + p + 8));
                for (auto r = std::lower_bound(keys.begin(), keys.end(), std::make_pair(h, 0u)); r != keys.end() && r->first == h; ++r)
                    found[k].push_back({r->second, p});
            }
        }
    };
    std::vector<std::thread> th;
    for (unsigned i = 1; i < std::min<unsigned>(4, std::max(1u, std::thread::hardware_concurrency())); ++i) th.emplace_back(run);
    run();
    for (auto& t : th) t.join();

    std::vector<std::vector<uint64_t>> hits(it.size());
    for (const auto& f : found)
        for (auto [i, p] : f) hits[i].push_back(p);
    std::vector<uint64_t> at(it.size(), kNotFound);
    std::vector<std::vector<uint64_t>> cand(it.size());
    for (size_t i = 0; i < it.size(); ++i) {
        if (hits[i].size() > kCap) continue;
        std::sort(hits[i].begin(), hits[i].end());   // several copies: the choice below does not depend on the threads
        for (uint64_t p : hits[i])
            if (holds(d, p, it[i])) cand[i].push_back(p);
        if (cand[i].size() == 1) at[i] = cand[i][0];
    }
    // the rest by the distance of the nearest placed item before (then after) it in the mapped copy's order
    std::vector<uint32_t> ord(it.size());
    for (uint32_t i = 0; i < ord.size(); ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return it[a].ref < it[b].ref; });
    for (bool more = true; more;) {
        more = false;
        for (ptrdiff_t r = 0; r < ptrdiff_t(ord.size()); ++r) {
            const uint32_t i = ord[r];
            if (at[i] != kNotFound) continue;
            for (int dir : {-1, 1}) {
                ptrdiff_t q = r + dir;
                while (q >= 0 && q < ptrdiff_t(ord.size()) && at[ord[q]] == kNotFound) q += dir;
                if (q < 0 || q >= ptrdiff_t(ord.size())) continue;
                const Item& n = it[ord[q]];
                if (DllSections::ref_section(n.ref) != DllSections::ref_section(it[i].ref)) continue;
                const uint64_t c = at[ord[q]] + it[i].ref - n.ref;
                if (holds(d, c, it[i]) && (cand[i].empty() || std::count(cand[i].begin(), cand[i].end(), c))) {
                    at[i] = c, more = true;
                    break;
                }
            }
        }
    }
    for (size_t i = 0; i < it.size(); ++i)   // copies at several places with no neighbour to choose: the first
        if (at[i] == kNotFound && !cand[i].empty()) at[i] = cand[i][0];
    return at;
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 0x100000001b3ull;
    return h;
}

// the file by its size, write time and first and last 4 KB
std::string file_key(const std::wstring& path, const std::vector<uint8_t>& d) {
    WIN32_FILE_ATTRIBUTE_DATA fa{};
    GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &fa);
    const uint64_t size = d.size(), n = std::min<uint64_t>(size, 4096);
    uint64_t h = fnv(&size, 8);
    h = fnv(&fa.ftLastWriteTime, 8, h);
    h = fnv(d.data(), n, h);
    h = fnv(d.data() + size - n, n, h);
    char b[24];
    snprintf(b, sizeof b, "%016llx", (unsigned long long)h);
    return b;
}

constexpr char kMagic[8] = {'O', 'S', 'R', 'M', 'A', 'P', '1', 0};

}  // namespace

std::vector<uint8_t> read_dll(const std::wstring& path) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open nvngx_dlss.dll");
    LARGE_INTEGER sz{};
    std::vector<uint8_t> d;
    DWORD got = 0;
    const bool ok = GetFileSizeEx(h, &sz) && sz.QuadPart < (1ll << 31) && (d.resize(size_t(sz.QuadPart)), true) &&
                    ReadFile(h, d.data(), DWORD(d.size()), &got, nullptr) && got == d.size();
    CloseHandle(h);
    if (!ok) throw std::runtime_error("cannot read nvngx_dlss.dll");
    return d;
}

Located locate_weights(const std::wstring& path, const std::vector<uint8_t>& d, const std::wstring& cache) {
    static std::mutex m;
    static std::string kept_key;
    static Located kept;
    std::lock_guard<std::mutex> l(m);
    const std::string key = file_key(path, d);
    const std::filesystem::path cf = cache.empty() ? std::filesystem::path() : std::filesystem::path(cache) / L"dlss-map" / (key + ".bin");
    if (key == kept_key) {
        Located r = kept;
        r.how += ", earlier in this process";
        return r;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<Item> it = items();
    std::vector<uint64_t> at;
    bool from_cache = false;
    if (!cf.empty()) {   // places found before for this file, each checked again
        std::ifstream f(cf, std::ios::binary);
        std::vector<char> c((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        uint64_t h = 0;
        if (c.size() == 16 + 8 * it.size() && !memcmp(c.data(), kMagic, 8) && (memcpy(&h, c.data() + 8, 8), h == fnv(c.data() + 16, c.size() - 16))) {
            at.resize(it.size());
            memcpy(at.data(), c.data() + 16, 8 * it.size());
            from_cache = true;
            for (size_t i = 0; i < it.size() && from_cache; ++i) from_cache = at[i] == kNotFound || holds(d, at[i], it[i]);
        }
    }
    if (!from_cache) {
        at = search(d, it);
        if (!cf.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(cf.parent_path(), ec);
            std::ofstream o(cf, std::ios::binary | std::ios::trunc);
            const uint64_t h = fnv(at.data(), 8 * at.size());
            o.write(kMagic, 8);
            o.write(reinterpret_cast<const char*>(&h), 8);
            o.write(reinterpret_cast<const char*>(at.data()), std::streamsize(8 * at.size()));
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    Located r;
    const size_t nk = std::size(kTensors), nl = std::size(kRrlL);
    r.k.assign(at.begin(), at.begin() + nk);
    r.l.assign(at.begin() + nk, at.begin() + nk + nl);
    r.m.assign(at.begin() + nk + nl, at.end() - 1);
    r.lut = at.back();
    char b[96];
    snprintf(b, sizeof b, from_cache ? "places from the cache, checked in %.0f ms" : "searched in %.0f ms", ms);
    r.how = b;
    kept_key = key, kept = r;
    return r;
}

std::string missing_items(const std::vector<uint64_t>& at, const char* group, std::string (*name)(size_t)) {
    std::string s;
    size_t n = 0;
    for (size_t i = 0; i < at.size(); ++i)
        if (at[i] == kNotFound && n++ < 3) s += (s.empty() ? "" : ", ") + name(i);
    if (!n) return "";
    if (n == at.size()) return std::string("nvngx_dlss.dll: the weights of 310.9.16 were not found in this file: none of the ") + group + " tensors";
    if (n > 3) s += " and " + std::to_string(n - 3) + " more";
    return std::string("nvngx_dlss.dll: the weights of 310.9.16 were not found in this file: ") + group + " tensor" + (n > 1 ? "s " : " ") + s;
}

}  // namespace osr
