// SPDX-License-Identifier: GPL-3.0-or-later
// Cache identity helpers: SHA-256 content digest, per-ID3D12Device instance token,
// and SharedWeightKey (isolated by model content + preset + owning device).
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <tuple>

namespace osr {

// Pure C++ SHA-256 (FIPS 180-4) for deterministic content-addressable cache keys.
inline std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(blk[4 * i]) << 24) | (uint32_t(blk[4 * i + 1]) << 16) | (uint32_t(blk[4 * i + 2]) << 8) | uint32_t(blk[4 * i + 3]);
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
    };
    const auto* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off + 64 <= len) {
        compress(p + off);
        off += 64;
    }
    uint8_t tail[128] = {};
    const size_t rem = len - off;
    if (rem) memcpy(tail, p + off, rem);
    tail[rem] = 0x80;
    const size_t total = rem < 56 ? 64 : 128;
    const uint64_t bits = uint64_t(len) * 8ull;
    for (int i = 0; i < 8; ++i) tail[total - 8 + i] = uint8_t((bits >> (56 - 8 * i)) & 0xffu);
    compress(tail);
    if (total == 128) compress(tail + 64);
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[4 * i] = uint8_t((h[i] >> 24) & 0xffu);
        out[4 * i + 1] = uint8_t((h[i] >> 16) & 0xffu);
        out[4 * i + 2] = uint8_t((h[i] >> 8) & 0xffu);
        out[4 * i + 3] = uint8_t(h[i] & 0xffu);
    }
    return out;
}

// Monotonic per-ID3D12Device COM instance token via ID3D12Object::GetPrivateData / SetPrivateData.
// Survives pointer address reuse after device recreation; does NOT add a COM reference to dev.
// Returns 0 if dev is null or does not support SetPrivateData (caller treats 0 as uncacheable).
inline uint64_t device_identity_token(ID3D12Device* dev) {
    if (!dev) return 0;
    static const GUID kDevTokGuid = {0x9d7a3c11u, 0x4b8eu, 0x4f12u, {0x9cu, 0x3au, 0x6eu, 0x51u, 0x2fu, 0x8bu, 0x04u, 0x7du}};
    static std::atomic<uint64_t> next_tok{1};
    uint64_t tok = 0;
    UINT sz = sizeof(tok);
    if (SUCCEEDED(dev->GetPrivateData(kDevTokGuid, &sz, &tok)) && sz == sizeof(tok) && tok != 0) return tok;
    tok = next_tok.fetch_add(1, std::memory_order_relaxed);
    if (FAILED(dev->SetPrivateData(kDevTokGuid, sizeof(tok), &tok))) return 0;
    uint64_t verify = 0;
    sz = sizeof(verify);
    if (SUCCEEDED(dev->GetPrivateData(kDevTokGuid, &sz, &verify)) && sz == sizeof(verify) && verify != 0) return verify;
    return 0;
}

inline uint64_t luid_to_u64(const LUID& l) {
    return (uint64_t(uint32_t(l.HighPart)) << 32) | uint64_t(l.LowPart);
}

// SharedWeights isolation key: (owning device + instance token, preset, layout variant flags, model content digest).
struct SharedWeightKey {
    ID3D12Device* dev = nullptr;
    uint64_t dev_token = 0;
    uint32_t preset = 0;
    uint32_t variant_flags = 0;
    uint64_t content_size = 0;
    std::array<uint8_t, 32> content_sha256{};

    bool operator<(const SharedWeightKey& o) const {
        return std::tie(dev, dev_token, preset, variant_flags, content_size, content_sha256) <
               std::tie(o.dev, o.dev_token, o.preset, o.variant_flags, o.content_size, o.content_sha256);
    }
    bool operator==(const SharedWeightKey& o) const {
        return std::tie(dev, dev_token, preset, variant_flags, content_size, content_sha256) ==
               std::tie(o.dev, o.dev_token, o.preset, o.variant_flags, o.content_size, o.content_sha256);
    }
};

}  // namespace osr
