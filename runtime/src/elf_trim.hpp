// SPDX-License-Identifier: GPL-3.0-or-later
// Edits the driver's RDNA4 code of a kernel before it goes into the PSO, same results:
// - s_setreg MODE[23] = 0: the driver writes it before every E4M3 conversion although nothing ever sets the bit (92 to 256 per C
//   64..128 block), and each one holds the wave's issue. One at the entry stays.
// The code keeps its size (s_code_end after it); anything not recognized leaves the ELF as it came.
#pragma once
#include "aco_pal.hpp"

namespace osr {

// dwords of a gfx12 instruction, 0 = unknown
inline uint32_t gfx12_dwords(uint32_t a, uint32_t b) {
    auto ext = [](uint32_t s) { s &= 0x1ff; return s == 255 || s == 250 || s == 233 || s == 234; };   // literal, DPP16, DPP8
    if (!(a >> 31)) {   // VOP1, VOP2, VOPC
        const uint32_t op = a >> 25;
        return ext(a) || op == 0x2c || op == 0x2d || op == 0x37 || op == 0x38 ? 2 : 1;
    }
    const bool l0 = (a & 0xff) == 255, l1 = (a >> 8 & 0xff) == 255;
    if (a >> 30 == 2) {
        if (a >> 23 == 0x17f) return 1;                                   // SOPP
        if (a >> 23 == 0x17d) return l0 ? 2 : 1;                          // SOP1
        if (a >> 23 == 0x17e) return l0 || l1 ? 2 : 1;                    // SOPC
        if (a >> 28 == 0xb) return (a >> 23 & 31) == 0x13 ? 2 : 1;        // SOPK, s_setreg_imm32_b32
        const uint32_t op = a >> 23 & 0x7f;                               // SOP2, s_fmaak / s_fmamk
        return l0 || l1 || op == 0x45 || op == 0x46 ? 2 : 1;
    }
    const uint32_t e = a >> 26;
    if (e == 0x32) {   // VOPD
        const uint32_t x = a >> 22 & 15, y = a >> 17 & 31;
        return (a & 0x1ff) == 255 || (b & 0x1ff) == 255 || x == 1 || x == 2 || y == 1 || y == 2 ? 3 : 2;
    }
    if (e == 0x35 || a >> 24 == 0xcc) return ext(b) || ext(b >> 9) || ext(b >> 18) ? 3 : 2;   // VOP3, VOP3P
    if (e == 0x36 || e == 0x3d) return 2;                                 // DS, SMEM
    if (e == 0x31 || e == 0x34 || e == 0x39 || e == 0x3b) return 3;       // buffer, image, sample, flat / global
    return 0;
}

inline bool trim_text(std::vector<uint32_t>& t) {
    constexpr uint32_t kEnd = 0xbf9f0000, kEndpgm = 0xbfb00000, kSetreg = 0xb98005c1, kWait = 0xbf88ff9e;
    std::vector<uint32_t> at;   // the instructions
    size_t p = 0;
    while (p < t.size() && t[p] != kEnd) {
        const uint32_t n = gfx12_dwords(t[p], p + 1 < t.size() ? t[p + 1] : 0);
        if (!n || p + n > t.size()) return false;
        at.push_back(uint32_t(p)), p += n;
    }
    for (size_t i = p; i < t.size(); ++i)
        if (t[i] != kEnd) return false;   // data after the code
    if (at.empty() || t[at.back()] != kEndpgm) return false;
    at.push_back(uint32_t(p));
    const size_t n = at.size() - 1;
    auto op = [&](size_t i) { return i < n ? t[at[i]] >> 16 : 0; };
    auto branch = [](uint32_t x) { return x >> 23 == 0x17f && (x >> 16 & 0x7f) >= 0x20 && (x >> 16 & 0x7f) <= 0x26; };   // s_branch, s_cbranch_*
    std::vector<uint8_t> dead(n), target(n + 1);
    bool zero = true;   // every write of MODE[23] is the 0
    for (size_t i = 0; i < n; ++i) {
        const uint32_t x = t[at[i]];
        if (x >> 23 == 0x17d) {
            const uint32_t o = x >> 8 & 0xff;
            if (o == 0x48 || o == 0x49) return false;   // s_setpc, s_swappc
        }
        if (branch(x)) {
            const int64_t to = int64_t(at[i]) + 1 + int16_t(x);
            const auto it = std::lower_bound(at.begin(), at.end(), uint32_t(to));
            if (to < 0 || it == at.end() || *it != to) return false;
            target[size_t(it - at.begin())] = 1;
        }
        if (x >> 28 == 0xb && ((x >> 23 & 31) == 0x12 || (x >> 23 & 31) == 0x13)) {   // s_setreg_b32, s_setreg_imm32_b32
            const uint32_t first = x >> 6 & 31, last = first + (x >> 11 & 31);
            if ((x & 63) == 1 && first <= 23 && last >= 23 && !(x == kSetreg && !t[at[i] + 1])) zero = false;
        }
    }
    if (!zero || std::count(t.begin(), t.begin() + p, kSetreg) < 2) return false;
    for (size_t i = 0; i < n; ++i) dead[i] = t[at[i]] == kSetreg;
    // An SGPR the SALU wrote is safe to read again after an s_wait_alu sa_sdst(0) or enough SALU instructions, and s_setreg is
    // one of them: one removed with such a write open (or right after a jump) leaves that wait in its place
    std::vector<uint8_t> wait(n);
    bool open = false;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t x = t[at[i]];
        open = open || target[i];
        wait[i] = open && dead[i];
        size_t k = i + 1;
        while (wait[i] && k < n && dead[k] && !target[k]) ++k;
        if (op(k) == 0xbf88 && !(t[at[k]] & 1)) wait[i] = 0;   // the next instruction left is that wait
        if (wait[i] || (op(i) == 0xbf88 && !(x & 1))) open = false;
        open = open || (x >> 30 == 2 && x >> 23 != 0x17f && x >> 23 != 0x17e && x != kSetreg);   // SALU but SOPP, SOPC
    }
    std::vector<uint32_t> to(n + 1), out{kSetreg, 0};
    for (size_t i = 0, o = out.size(); i <= n; ++i) {
        to[i] = uint32_t(o);   // a jump here also runs the wait
        o += i < n && wait[i];
        o += i < n && !dead[i] ? at[i + 1] - at[i] : 0;
    }
    out.reserve(t.size());
    for (size_t i = 0; i < n; ++i) {
        if (wait[i]) out.push_back(kWait);
        if (dead[i]) continue;
        uint32_t x = t[at[i]];
        if (branch(x)) {
            const size_t k = size_t(std::lower_bound(at.begin(), at.end(), uint32_t(int64_t(at[i]) + 1 + int16_t(x))) - at.begin());
            x = (x & 0xffff0000u) | uint16_t(int32_t(to[k]) - int32_t(to[i]) - 1);
        } else if (op(i) == 0xbf87 && (x >> 7 & 15)) {   // s_delay_alu: the second hint counts instructions
            const uint32_t skip = x >> 4 & 7;
            uint32_t gone = 0;
            for (size_t k = i + 1; k < i + 1 + skip && k < n; ++k) gone += dead[k];
            x -= gone << 4;
        }
        out.push_back(x);
        out.insert(out.end(), t.begin() + at[i] + 1, t.begin() + at[i + 1]);
    }
    if (out.size() > p && out.size() + 48 > t.size()) return false;   // the prefetch reads past the end
    out.resize(t.size(), kEnd);
    t.swap(out);
    return true;
}

inline void elf_trim(std::vector<uint8_t>& elf) {
    try {
        const aco::Elf e(elf);
        const aco::Section& s = e.sections[e.find(".text")];
        if (s.size % 4) return;
        std::vector<uint32_t> t(size_t(s.size / 4));
        memcpy(t.data(), elf.data() + s.offset, size_t(s.size));
        if (trim_text(t)) memcpy(elf.data() + s.offset, t.data(), size_t(s.size));
    } catch (const std::exception&) {}
}

}  // namespace osr
