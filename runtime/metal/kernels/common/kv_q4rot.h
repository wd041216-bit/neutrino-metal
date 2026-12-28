#pragma once

#include <metal_stdlib>

using namespace metal;

// Orthogonal 128-pt Walsh-Hadamard transform (H_128 = H_2^{\otimes 7} / sqrt(128)) and
// symmetric signed int4 [-7..+7] pack/unpack helpers for Q4Rot KV pages (66 B/tok-head).
constant constexpr float kSplashQ4RotInvSqrt128 = 0.08838834764831845f;

// Lane l holds contiguous elements [4*l, 4*l + 3].
__attribute__((always_inline)) inline float4 splash_q4rot_fwht128_vec4(float4 v, uint lane) {
#pragma clang fp reassociate(off)
  float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
  v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
#pragma unroll
  for (ushort s = 1; s < 32; s <<= 1) {
    float4 o = simd_shuffle_xor(v, s);
    v = ((lane & s) == 0u) ? (v + o) : (o - v);
  }
  return v * kSplashQ4RotInvSqrt128;
}

// Lane l holds strided elements l + 32*i (i = 0..3).
__attribute__((always_inline)) inline void splash_q4rot_fwht128_strided(thread float (&x)[4], uint lane) {
#pragma clang fp reassociate(off)
#pragma unroll
  for (ushort s = 1; s < 32; s <<= 1) {
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
      float o = simd_shuffle_xor(x[i], s);
      x[i] = ((lane & s) == 0u) ? (x[i] + o) : (o - x[i]);
    }
  }
  float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
  x[0] = (a0 + a2) * kSplashQ4RotInvSqrt128;
  x[1] = (a1 + a3) * kSplashQ4RotInvSqrt128;
  x[2] = (a0 - a2) * kSplashQ4RotInvSqrt128;
  x[3] = (a1 - a3) * kSplashQ4RotInvSqrt128;
}

__attribute__((always_inline)) inline int splash_q4rot_quantize(float v, half scale) {
  float s = float(scale);
  return s > 0.0f ? clamp(int(rint(v / s)), -7, 7) : 0;
}

__attribute__((always_inline)) inline uchar splash_q4rot_pack(int lo, int hi) {
  return uchar((lo & 0xF) | ((hi & 0xF) << 4));
}

__attribute__((always_inline)) inline int8_t splash_q4rot_unpack_lo(uchar b) {
  return int8_t(as_type<int8_t>(uchar(b << 4)) >> 4);
}

__attribute__((always_inline)) inline int8_t splash_q4rot_unpack_hi(uchar b) {
  return int8_t(as_type<int8_t>(b) >> 4);
}

// 64 threads (local_tid = band * 32 + lane) unpack one 32-token x 128-dim K page (2048 B -> 4096 B).
__attribute__((always_inline)) inline void splash_q4rot_unpack_k_page(device const uchar *src_keys,
                                                                      threadgroup int8_t *dst_k,
                                                                      uint local_tid) {
  const uint tok = local_tid >> 1;
  const uint half_d = local_tid & 1u;
  const device uint4 *src = reinterpret_cast<const device uint4 *>(src_keys + tok * 64u + half_d * 32u);
  threadgroup char4 *dst = reinterpret_cast<threadgroup char4 *>(dst_k + tok * 128u + half_d * 64u);
#pragma unroll
  for (uint c = 0u; c < 2u; ++c) {
    const uint4 w4 = src[c];
    const uint words[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const uchar4 u = as_type<uchar4>(words[j]);
      dst[c * 8u + j * 2u + 0u] = char4(splash_q4rot_unpack_lo(u.x), splash_q4rot_unpack_hi(u.x),
                                        splash_q4rot_unpack_lo(u.y), splash_q4rot_unpack_hi(u.y));
      dst[c * 8u + j * 2u + 1u] = char4(splash_q4rot_unpack_lo(u.z), splash_q4rot_unpack_hi(u.z),
                                        splash_q4rot_unpack_lo(u.w), splash_q4rot_unpack_hi(u.w));
    }
  }
}

// One simdgroup unpacks its 16 packed byte-dims (32 actual dims) x 32 tokens of V (512 B -> 1024 B).
// Output layout: [dim=32][token=32] matching tensor(dst_v, extents<int, 32, 32>(), {1, 32}).
__attribute__((always_inline)) inline void splash_q4rot_unpack_v_sg(device const uchar *src_values,
                                                                    threadgroup int8_t *dst_v,
                                                                    uint sg, uint lane) {
  const uint base_b = sg * 16u;
  const uint db = lane >> 1;
  const uint half_t = (lane & 1u) * 16u;
  const uint4 raw = *reinterpret_cast<const device uint4 *>(src_values + (base_b + db) * 32u + half_t);
  threadgroup char4 *dst_lo = reinterpret_cast<threadgroup char4 *>(dst_v + (2u * db) * 32u + half_t);
  threadgroup char4 *dst_hi = reinterpret_cast<threadgroup char4 *>(dst_v + (2u * db + 1u) * 32u + half_t);
  const uint words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const uchar4 u = as_type<uchar4>(words[j]);
    dst_lo[j] = char4(splash_q4rot_unpack_lo(u.x), splash_q4rot_unpack_lo(u.y),
                      splash_q4rot_unpack_lo(u.z), splash_q4rot_unpack_lo(u.w));
    dst_hi[j] = char4(splash_q4rot_unpack_hi(u.x), splash_q4rot_unpack_hi(u.y),
                      splash_q4rot_unpack_hi(u.z), splash_q4rot_unpack_hi(u.w));
  }
}
