// SPDX-License-Identifier: GPL-3.0-or-later
// Texture formats on the CPU for the validators (--fc / --fd / --fm / --fe / --fo, --fmthw), written apart from the
// runtime's table (src/fmt_x.hpp) and checked against what the GPU's own views and blits give (--fmthw).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace fmtv {

// layout: channels from the lowest bit up with their widths (x: unused bits), then the kind: u UNORM, s SNORM,
// f float (16 / 32 bits), e extended range (R10G10B10_XR_BIAS_A2)
struct Format { int dxgi, vk; const char* layout; };
inline const Format kFormats[] = {
    {11, 91, "r16g16b16a16u"}, {13, 92, "r16g16b16a16s"}, {10, 97, "r16g16b16a16f"}, {9, 0, "r16g16b16a16f"},
    {35, 77, "r16g16u"}, {37, 78, "r16g16s"}, {34, 83, "r16g16f"}, {56, 70, "r16u"}, {58, 71, "r16s"}, {54, 76, "r16f"},
    {6, 0, "r32g32b32f"}, {5, 0, "r32g32b32f"}, {2, 109, "r32g32b32a32f"}, {16, 103, "r32g32f"}, {41, 100, "r32f"},
    {28, 37, "r8g8b8a8u"}, {87, 44, "b8g8r8a8u"}, {24, 64, "r10g10b10a2u"}, {0, 51, "r8g8b8a8u"},
    {31, 38, "r8g8b8a8s"}, {0, 52, "r8g8b8a8s"}, {0, 45, "b8g8r8a8s"}, {49, 16, "r8g8u"}, {48, 0, "r8g8u"}, {51, 17, "r8g8s"},
    {61, 9, "r8u"}, {60, 0, "r8u"}, {63, 10, "r8s"}, {89, 0, "r10g10b10a2e"},
    {0, 58, "b10g10r10a2u"},
    {85, 4, "b5g6r5u"}, {0, 5, "r5g6b5u"}, {86, 8, "b5g5r5a1u"}, {0, 6, "a1b5g5r5u"}, {0, 7, "a1r5g5b5u"},
    {115, 1000340000, "b4g4r4a4u"}, {191, 2, "a4b4g4r4u"}, {0, 3, "a4r4g4b4u"}, {0, 1000340001, "r4g4b4a4u"},
    {55, 124, "r16u"}, {40, 126, "r32f"}, {45, 129, "r24x8u"}, {53, 0, "r16f"},
};

struct Codec {
    int off[4] = {}, bits[4] = {}, bytes = 0;
    char kind = 0;
    explicit Codec(const char* l) {
        int at = 0;
        for (; l[1]; ) {
            const char c = *l;
            const int n = int(strtol(l + 1, const_cast<char**>(&l), 10));
            for (int i = 0; i < 4; ++i) if (c == "rgba"[i]) off[i] = at, bits[i] = n;
            at += n;
        }
        kind = *l, bytes = at / 8;
    }
};
inline Codec by_dxgi(int f) { for (auto& x : kFormats) if (f && x.dxgi == f) return Codec(x.layout); throw std::runtime_error("no codec for DXGI format " + std::to_string(f)); }
inline Codec by_vk(int f) { for (auto& x : kFormats) if (f && x.vk == f) return Codec(x.layout); throw std::runtime_error("no codec for VkFormat " + std::to_string(f)); }

inline double from_half(uint32_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(m + 1024.0, e - 25) : std::ldexp(double(m), -24);
    return h & 0x8000 ? -v : v;
}
inline uint16_t to_half(double v) {   // to nearest even
    const uint16_t s = std::signbit(v) ? 0x8000 : 0;
    v = std::fabs(v);
    if (std::isnan(v)) return s | 0x7e00;
    if (v >= 65520.0) return s | 0x7c00;
    if (v < std::ldexp(1.0, -14)) return uint16_t(s | uint32_t(std::nearbyint(std::ldexp(v, 24))));
    int e;
    std::frexp(v, &e);
    return uint16_t(s | ((uint32_t(e + 13) << 10) + uint32_t(std::nearbyint(std::ldexp(v, 11 - e)))));   // the implicit bit carries into e
}
inline uint32_t channel(const Codec& c, const uint8_t* t, int i) {
    uint64_t w = 0;
    memcpy(&w, t + c.off[i] / 8, size_t(std::min(8, c.bytes - c.off[i] / 8)));
    return uint32_t((w >> (c.off[i] % 8)) & ((1ull << c.bits[i]) - 1));
}
inline double decode(const Codec& c, uint32_t k, int i) {
    const int n = c.bits[i];
    if (!n) return i == 3 ? 1.0 : 0.0;
    const double top = double((1ull << n) - 1);
    if (c.kind == 'f') { if (n == 16) return from_half(k); float f; memcpy(&f, &k, 4); return f; }
    if (c.kind == 's') { const int32_t v = int32_t(k << (32 - n)) >> (32 - n); return std::max(-1.0, v / double((1ll << (n - 1)) - 1)); }
    if (c.kind == 'e' && i < 3) return (double(k) - 384.0) / 510.0;
    return k / top;
}
inline uint32_t encode(const Codec& c, double v, int i) {
    const int n = c.bits[i];
    const double top = double((1ull << n) - 1);
    if (c.kind == 'f') { if (n == 16) return to_half(v); const float f = float(v); uint32_t k; memcpy(&k, &f, 4); return k; }
    if (std::isnan(v)) v = 0;
    if (c.kind == 's') return uint32_t(int32_t(std::nearbyint(std::clamp(v, -1.0, 1.0) * double((1ll << (n - 1)) - 1)))) & uint32_t(top);
    if (c.kind == 'e' && i < 3) return uint32_t(std::clamp(std::nearbyint(std::clamp(v, -1.0, 2.0) * 510.0 + 384.0), 0.0, 1023.0));
    v = std::clamp(v, 0.0, 1.0);
    return uint32_t(std::nearbyint(v * top));
}
inline void read_texel(const Codec& c, const uint8_t* t, double v[4]) { for (int i = 0; i < 4; ++i) v[i] = decode(c, c.bits[i] ? channel(c, t, i) : 0, i); }
inline void write_texel(const Codec& c, uint8_t* t, const double v[4]) {
    memset(t, 0, size_t(c.bytes));
    for (int i = 0; i < 4; ++i) {
        if (!c.bits[i]) continue;
        const uint64_t k = uint64_t(encode(c, v[i], i)) << (c.off[i] % 8);
        for (int b = 0; b < 8 && c.off[i] / 8 + b < c.bytes; ++b) t[c.off[i] / 8 + b] |= uint8_t(k >> (8 * b));
    }
}
// texels of `base` -> the same values stored in `to`; ref: what those read back as, in `base` again
inline std::vector<uint8_t> convert(const std::vector<uint8_t>& d, const Codec& base, const Codec& to, bool ref) {
    const size_t n = d.size() / size_t(base.bytes);
    std::vector<uint8_t> o(n * size_t(ref ? base.bytes : to.bytes));
    uint8_t t[16];
    double v[4];
    for (size_t i = 0; i < n; ++i) {
        read_texel(base, d.data() + i * size_t(base.bytes), v);
        write_texel(to, ref ? t : o.data() + i * size_t(to.bytes), v);
        if (ref) read_texel(to, t, v), write_texel(base, o.data() + i * size_t(base.bytes), v);
    }
    return o;
}

// --fmthw: texels `d` as the GPU read them (4 floats each) against read_texel: 1 when some value is more than 1e-6 apart
// (a UNORM / SNORM view may round a little off), or a float's not the same
inline int read_check(const Codec& c, const std::vector<uint8_t>& d, const float* got) {
    double mx = 0;
    uint64_t off = 0;
    const size_t n = d.size() / size_t(c.bytes);
    for (size_t i = 0; i < n; ++i) {
        double v[4];
        read_texel(c, d.data() + i * size_t(c.bytes), v);
        for (int k = 0; k < 4; ++k) {
            const double g = got[4 * i + k];
            if (std::isnan(v[k]) && std::isnan(g)) continue;
            if (float(v[k]) == float(g)) continue;
            const double e = std::fabs(g - v[k]);
            mx = std::max(mx, e);
            off += c.kind == 'f' && c.bits[k] ? std::fabs(v[k]) >= 1.2e-38 : !(e <= 1e-6);   // f32 denormals: the view flushes them
        }
    }
    printf("%zu texels, %llu values off, largest difference %g\n", n, (unsigned long long)off, mx);
    return off != 0;
}

// --fmtout <raw dir> <rgba16f dir> <ow> <oh> <frames> <format> <d3d|vk>: the frames of an output texture of that format
// against the encoding of the rgba16f frames of the same run: texels apart, exit 3
// when one is by more than a code of 16 bits (the kernel's f32 product by 65535 or 32767, on what lies next to a half code)
inline int out_check(const std::string& rd, const std::string& fd, uint32_t ow, uint32_t oh, int nf, const Codec& c) {
    int bad = 0;
    for (int f = 0; f < nf; ++f) {
        char n[32];
        snprintf(n, sizeof n, "/f%04d", f);
        std::vector<uint8_t> a(size_t(ow) * oh * size_t(c.bytes)), b(size_t(ow) * oh * 8);
        std::ifstream ia(rd + n + ".raw", std::ios::binary), ib(fd + n + ".rgba16f", std::ios::binary);
        if (!ia.read(reinterpret_cast<char*>(a.data()), std::streamsize(a.size())) || !ib.read(reinterpret_cast<char*>(b.data()), std::streamsize(b.size()))) {
            printf("frame %d: MISSING\n", f), ++bad;
            continue;
        }
        const Codec base("r16g16b16a16f");
        uint64_t off = 0;
        double mx = 0, lo = 1e9, hi = -1e9;
        for (size_t i = 0; i < size_t(ow) * oh; ++i) {
            double v[4], w[4];
            uint8_t t[16];
            read_texel(base, b.data() + 8 * i, v), write_texel(c, t, v);
            if (!memcmp(t, a.data() + i * size_t(c.bytes), size_t(c.bytes))) { lo = std::min(lo, v[1]), hi = std::max(hi, v[1]); continue; }
            ++off;
            read_texel(c, a.data() + i * size_t(c.bytes), w), read_texel(c, t, v);
            for (int k = 0; k < 4; ++k) mx = std::max(mx, std::fabs(v[k] - w[k]));
        }
        printf("frame %d: %llu of %llu texels differ, by at most %g (green %g to %g)\n", f, (unsigned long long)off, (unsigned long long)ow * oh, mx, lo, hi);
        bad += mx > 1.001 / ((1 << (c.kind == 's' ? 15 : 16)) - 1);
    }
    return bad ? 3 : 0;
}

}  // namespace fmtv
