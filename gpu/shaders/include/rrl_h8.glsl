// SPDX-License-Identifier: GPL-3.0-or-later
// E4M3 without an E4M3 type (RDNA3 has no FP8 in the ALU or the WMMA): E4M3 values held as f16 / f32, codes by integer
// ops; the same values and codes as the native conversions of RDNA4 (gpu/tools/h8_check.py, every f32 sign / exponent with
// random mantissas and all ties, every code). Rounding by the magic constant of the rdna3-fp8 notes (MIT): with z = |x|
// clamped to [2^-6, 448] and C = 1.5 2^(E + 20), E = exponent of z, the f32 add |x| + C rounds |x| to a multiple of
// 2^(E - 3), ties to even, and the subtraction is exact; the floor 2^-6 gives the subnormal step 2^-9.
#ifndef RRL_H8_GLSL
#define RRL_H8_GLSL
uint h8_c(float ax) { return (floatBitsToUint(clamp(ax, 0.015625, 448.0)) & 0x7F800000u) + 0x0A400000u; }
// the E4M3 value of x (round to nearest even), sign kept; |x| <= 464, not NaN (callers clamp unless their bounds hold)
// C without the sign (the rounding of x + C with C = 1.5 2^(E + 20) is symmetric: |x| < 2^(E + 1) keeps x + C in C's
// binade for both signs and C is an even multiple of the step) and made inside two fmas, C = 2^E x 1.5 2^20 being exact:
// and + max + 2 fma, against and + max + add + sign merge + add + sub (tools/h8_fma_check.py: same
// bits). The clamp to 448 is not needed for the exponent (448 .. 464 has the exponent of 448). A negative x that rounds
// to 0 gives +0, not -0 (the same products in the WMMAs)
float h8v(float x) {
    const float e = max(uintBitsToFloat(floatBitsToUint(x) & 0x7F800000u), 0.015625);
    precise float y = fma(e, 1572864.0, x);
    precise float r = fma(e, -1572864.0, y);
    return r;
}
// H8P (not the RDNA4 bits): two values to f16 (RNE) first, then the same magic-constant rounding on the packed pair (f16
// C = 1.5 2^(E + 7), floor 2^-6): 3 VALU per value instead of 4, but f32 -> f16 -> E4M3 rounds twice (about 1 value in
// 256 lands one E4M3 step off, next to a tie)
f16vec2 h8p(vec2 v) {
    const f16vec2 h = f16vec2(v);
    const f16vec2 e = unpackFloat2x16(pack32(max(unpack16(packFloat2x16(h) & 0x7C007C00u), u16vec2(0x2400u))));
    precise f16vec2 y = fma(e, f16vec2(192.0), h);   // C = 2^E x 1.5 2^7 unsigned, as h8v
    precise f16vec2 r = fma(e, f16vec2(-192.0), y);
    return r;
}
// the E4M3 code of x clamped to +-448 (not NaN): bits(|x| + C) - bits(C) = the grid step k, code = 8 (E + 6) + k
uint h8code(float x) {
    const float ax = min(abs(x), 448.0);
    const uint cb = h8_c(ax);
    precise float y = ax + uintBitsToFloat(cb);
    return (floatBitsToUint(y) - cb + (cb >> 20) - 1132u) | ((floatBitsToUint(x) >> 24) & 0x80u);
}
// the four codes of a word widened by shifts (the code's bits as f16 = its value x 2^-8, exact): (b0, b2) and (b1, b3)
f16vec2 h8e(uint w) { return unpackFloat2x16(((w << 8) & 0x80008000u) | ((w << 7) & 0x3F803F80u)) * float16_t(256.0); }
f16vec2 h8o(uint w) { return unpackFloat2x16((w & 0x80008000u) | ((w >> 1) & 0x3F803F80u)) * float16_t(256.0); }
#endif
