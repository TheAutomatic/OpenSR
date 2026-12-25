// SPDX-License-Identifier: GPL-3.0-or-later
// An output pixel in the game's output format (runtime/src/context.hpp Fmt: 1 RGBA8, 2 BGRA8, 3 RGB10A2,
// 10 R11G11B10F, 11 RGBA32F, 13 R9G9B9E5, 14 RGBA8 sRGB, 15 BGRA8 sRGB), texel x of the row at byte address `row`, for CopyTextureRegion. Used by
// the output kernels (hl_output, rrl_down) and osr_pack. Needs the buffer reference extensions.
layout(buffer_reference, std430, buffer_reference_align = 4) buffer OsrPkU32 { uint v; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer OsrPkU32x4 { uvec4 v; };

// f32 -> unsigned small float with `mb` mantissa bits (round to nearest even, negatives and NaN to 0, clamp to max)
uint small_float(float f, uint mb) {
    if (!(f > 0.0)) return 0u;
    uint b = floatBitsToUint(f);
    int e = int((b >> 23) & 255u) - 127;
    uint maxv = (30u << mb) | ((1u << mb) - 1u);
    if (e > 15) return isinf(f) ? (31u << mb) : maxv;
    uint m = b & 0x7FFFFFu;
    uint sh = 23u - mb;
    if (e < -14) {   // denormal
        uint full = m | 0x800000u;
        uint s = sh + uint(-14 - e);
        if (s > 24u) return 0u;
        uint q = full >> s, rem = full & ((1u << s) - 1u), half_ = 1u << (s - 1u);
        if (rem > half_ || (rem == half_ && (q & 1u) != 0u)) ++q;
        return q;
    }
    uint q = (uint(e + 15) << mb) | (m >> sh);
    uint rem = m & ((1u << sh) - 1u), half_ = 1u << (sh - 1u);
    if (rem > half_ || (rem == half_ && (q & 1u) != 0u)) ++q;
    return min(q, maxv);
}

// float -> R9G9B9E5_SHAREDEXP with round-to-zero (D3D11.3 functional spec 3.2.2 / hardware typed UAV store):
// clamp each channel to [0, 65408] (NaN -> 0), shared exponent e = max(-16, floor(log2(max_c))) + 16,
// mantissas = trunc(c / 2^(e - 24)). Exact for any fp32.
uint e5_mant(float x, uint e) {
    uint b = floatBitsToUint(x), be = b >> 23, sh = 126u + e - be;
    return be == 0u || sh > 31u ? 0u : ((b & 0x7fffffu) | 0x800000u) >> sh;
}
uint pack_rgb9e5(vec3 c) {
    c = vec3(c.x > 0.0 ? min(c.x, 65408.0) : 0.0,
             c.y > 0.0 ? min(c.y, 65408.0) : 0.0,
             c.z > 0.0 ? min(c.z, 65408.0) : 0.0);
    uint e = max(floatBitsToUint(max(c.x, max(c.y, c.z))) >> 23, 111u) - 111u;
    return e5_mant(c.x, e) | (e5_mant(c.y, e) << 9) | (e5_mant(c.z, e) << 18) | (e << 27);
}

void osr_pack_store(uint64_t row, uint x, int fmt, vec4 c) {
    if (fmt == 11) {
        OsrPkU32x4(row + uint64_t(x << 4u)).v = floatBitsToUint(c);
        return;
    }
    uint w;
    if (fmt == 1 || fmt == 2 || fmt >= 14) {   // 14 / 15: RGBA8 / BGRA8 sRGB, colour encoded with the sRGB curve
        vec4 v = clamp(c, 0.0, 1.0);
        if (fmt >= 14) v.rgb = mix(12.92 * v.rgb, 1.055 * pow(v.rgb, vec3(1.0 / 2.4)) - 0.055, greaterThan(v.rgb, vec3(0.0031308)));
        uvec4 k = uvec4(roundEven(v * 255.0));
        if (fmt == 2 || fmt == 15) k = k.zyxw;
        w = k.x | (k.y << 8) | (k.z << 16) | (k.w << 24);
    } else if (fmt == 3) {
        uvec3 k = uvec3(roundEven(clamp(c.rgb, 0.0, 1.0) * 1023.0));
        w = k.x | (k.y << 10) | (k.z << 20) | (uint(roundEven(clamp(c.a, 0.0, 1.0) * 3.0)) << 30);
    } else if (fmt == 10) {
        w = small_float(c.r, 6u) | (small_float(c.g, 6u) << 11) | (small_float(c.b, 5u) << 22);
    } else {   // 13
        w = pack_rgb9e5(c.rgb);
    }
    OsrPkU32(row + uint64_t(x << 2u)).v = w;
}

#ifdef OPACK
// unsigned small float with `mb` mantissa bits -> its exact f32 value
float small_value(uint q, uint mb) {
    const uint e = q >> mb, m = q & ((1u << mb) - 1u);
    return e == 0u ? ldexp(float(m), -14 - int(mb)) : ldexp(float(m | (1u << mb)), int(e) - 15 - int(mb));
}
// For a typed UAV of format 1, 2, 3, 10, 11 or 13 (f32 data, the texture's own channel order): a value that the store
// turns into the bits osr_pack_store writes. UNORM: the code k as (k + 1/4) / (2^n - 1), k whether the store rounds or
// truncates; R11G11B10F, R9G9B9E5: the code's exact value; RGBA32F: as it is.
vec4 osr_pack_value(int fmt, vec4 c) {
    if (fmt == 10) {
        const uint r = small_float(c.r, 6u), g = small_float(c.g, 6u), b = small_float(c.b, 5u);
        return vec4(small_value(r, 6u), small_value(g, 6u), small_value(b, 5u), 1.0);
    }
    if (fmt == 11) return c;
    if (fmt == 13) {
        const uint w = pack_rgb9e5(c.rgb);
        return vec4(vec3(uvec3(w, w >> 9, w >> 18) & 511u) * uintBitsToFloat(((w >> 27) + 103u) << 23), 1.0);
    }
    if (fmt == 3) return vec4((roundEven(clamp(c.rgb, 0.0, 1.0) * 1023.0) + 0.25) / 1023.0, (roundEven(clamp(c.a, 0.0, 1.0) * 3.0) + 0.25) / 3.0);
    return (roundEven(clamp(c, 0.0, 1.0) * 255.0) + 0.25) / 255.0;   // 1, 2 (BGRA8: the store swaps)
}
#endif
