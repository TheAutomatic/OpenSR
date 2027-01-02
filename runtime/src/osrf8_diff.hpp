// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Self-contained SHA-256 and OSRF8DIFF1 (XOR delta patch) applier for OpenSR Preset K FP8 weights.
// Zero external dependencies; mirrors tools/osrf8_delta.py byte-for-byte.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace osr::f8diff {

struct Sha256 {
    std::array<uint32_t, 8> h = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t total_len = 0;
    uint8_t buf[64] = {};
    size_t buf_len = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(block[4 * i]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
                   (uint32_t(block[4 * i + 2]) << 8) | uint32_t(block[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) {
        total_len += len;
        while (len > 0) {
            const size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
    }

    std::array<uint8_t, 32> finalize() {
        const uint64_t bit_len = total_len * 8u;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            while (buf_len < 64) buf[buf_len++] = 0;
            compress(buf);
            buf_len = 0;
        }
        while (buf_len < 56) buf[buf_len++] = 0;
        for (int i = 7; i >= 0; --i) buf[buf_len++] = uint8_t((bit_len >> (i * 8)) & 0xffu);
        compress(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = uint8_t((h[i] >> 24) & 0xffu);
            out[4 * i + 1] = uint8_t((h[i] >> 16) & 0xffu);
            out[4 * i + 2] = uint8_t((h[i] >> 8) & 0xffu);
            out[4 * i + 3] = uint8_t(h[i] & 0xffu);
        }
        return out;
    }

    static std::array<uint8_t, 32> digest(const uint8_t* data, size_t len) {
        Sha256 s;
        s.update(data, len);
        return s.finalize();
    }
};

inline uint32_t read_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t read_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

inline bool is_diff_magic(const uint8_t* data, size_t len) {
    static constexpr uint8_t kMagic[12] = {'O', 'S', 'R', 'F', '8', 'D', 'I', 'F', 'F', '1', 0, 0};
    return len >= 12 && std::memcmp(data, kMagic, 12) == 0;
}

// Applies an OSRF8DIFF1 patch to canonical base payload (wb8 + ws8 + bias).
// Returns true on success with reconstructed target payload in `out_wb8`, `out_ws8`, `out_bias`.
inline bool apply_patch(const std::vector<uint8_t>& patch,
                        const std::vector<uint8_t>& base_wb8,
                        const std::vector<float>& base_ws8,
                        const std::vector<float>& base_bias,
                        std::vector<uint8_t>& out_wb8,
                        std::vector<float>& out_ws8,
                        std::vector<float>& out_bias,
                        std::string& out_tag,
                        std::string& err) {
    static constexpr size_t kHdrSize = 192;
    if (patch.size() < kHdrSize) { err = "patch too small"; return false; }
    if (!is_diff_magic(patch.data(), patch.size())) { err = "bad OSRF8DIFF1 magic"; return false; }
    const uint32_t ver = read_u32(patch.data() + 12);
    const uint32_t codec = read_u32(patch.data() + 16);
    const uint32_t wb8_len = read_u32(patch.data() + 20);
    const uint32_t ws8_len = read_u32(patch.data() + 24);
    const uint32_t bias_len = read_u32(patch.data() + 28);
    if (ver != 1 || codec != 0) { err = "unsupported OSRF8DIFF1 version/codec"; return false; }
    if (wb8_len != base_wb8.size() || ws8_len != base_ws8.size() || bias_len != base_bias.size()) {
        err = "base dimension mismatch";
        return false;
    }
    const uint8_t* base_sha = patch.data() + 32;
    const uint8_t* target_sha = patch.data() + 64;
    const uint8_t* body_sha = patch.data() + 96;
    const uint32_t zr_cnt = read_u32(patch.data() + 128);
    const uint32_t ch_cnt = read_u32(patch.data() + 132);
    const uint64_t body_bytes = read_u64(patch.data() + 136);
    char tag_buf[33] = {};
    std::memcpy(tag_buf, patch.data() + 144, 32);
    out_tag = tag_buf;
    for (int i = 0; i < 4; ++i)
        if (read_u32(patch.data() + 176 + 4 * i) != 0) { err = "non-zero reserved header field"; return false; }

    if (patch.size() - kHdrSize != body_bytes) { err = "body size mismatch"; return false; }
    const uint8_t* body = patch.data() + kHdrSize;
    const auto got_body_sha = Sha256::digest(body, size_t(body_bytes));
    if (std::memcmp(got_body_sha.data(), body_sha, 32) != 0) { err = "body_sha256 mismatch"; return false; }

    // Assemble canonical base payload
    const size_t total = base_wb8.size() + base_ws8.size() * 4u + base_bias.size() * 4u;
    std::vector<uint8_t> buf(total);
    std::memcpy(buf.data(), base_wb8.data(), base_wb8.size());
    std::memcpy(buf.data() + base_wb8.size(), base_ws8.data(), base_ws8.size() * 4u);
    std::memcpy(buf.data() + base_wb8.size() + base_ws8.size() * 4u, base_bias.data(), base_bias.size() * 4u);

    const auto got_base_sha = Sha256::digest(buf.data(), buf.size());
    if (std::memcmp(got_base_sha.data(), base_sha, 32) != 0) {
        err = "base_sha256 mismatch (stock DLL weights do not match patch base)";
        return false;
    }

    size_t pos = 0;
    size_t prev_end = 0;
    for (uint32_t i = 0; i < zr_cnt; ++i) {
        if (pos + 8 > body_bytes) { err = "truncated zero_range table"; return false; }
        const uint32_t off = read_u32(body + pos);
        const uint32_t ln = read_u32(body + pos + 4);
        pos += 8;
        if (ln == 0 || off < prev_end || size_t(ln) > total || size_t(off) > total - size_t(ln)) {
            err = "invalid zero_range";
            return false;
        }
        std::memset(buf.data() + off, 0, ln);
        prev_end = size_t(off) + size_t(ln);
    }

    prev_end = 0;
    for (uint32_t i = 0; i < ch_cnt; ++i) {
        if (pos + 8 > body_bytes) { err = "truncated chunk header"; return false; }
        const uint32_t off = read_u32(body + pos);
        const uint32_t ln = read_u32(body + pos + 4);
        pos += 8;
        if (ln == 0 || off < prev_end || size_t(ln) > total || size_t(off) > total - size_t(ln) ||
            size_t(ln) > body_bytes - pos) {
            err = "invalid chunk bounds";
            return false;
        }
        for (uint32_t k = 0; k < ln; ++k) buf[off + k] ^= body[pos + k];
        pos += ln;
        prev_end = size_t(off) + size_t(ln);
    }
    if (pos != body_bytes) { err = "trailing bytes in patch body"; return false; }

    const auto got_target_sha = Sha256::digest(buf.data(), buf.size());
    if (std::memcmp(got_target_sha.data(), target_sha, 32) != 0) {
        err = "target_sha256 mismatch after apply";
        return false;
    }

    out_wb8.resize(base_wb8.size());
    out_ws8.resize(base_ws8.size());
    out_bias.resize(base_bias.size());
    std::memcpy(out_wb8.data(), buf.data(), base_wb8.size());
    std::memcpy(out_ws8.data(), buf.data() + base_wb8.size(), base_ws8.size() * 4u);
    std::memcpy(out_bias.data(), buf.data() + base_wb8.size() + base_ws8.size() * 4u, base_bias.size() * 4u);
    return true;
}

}  // namespace osr::f8diff
