// High-throughput FV51 kernels for Neutrino-2 on Apple M4 Max:
//   - Branchless 4 KB L1-locked Trellis LUT decoder (bit-exact match to 128 KB cb128k)
//   - Single-read multi-block SwiGLU+R51 and R51-2304/3072 rotations (8x-9x less traffic)
//   - M=1 fused R51+router+topk and fused MoE down+combine+short_conv
//   - M=1 k128 o_proj / kv_nf5 kernels (fewer TG barriers, higher occupancy)

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "metal/abi/Fv51.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/MoE.h"
#include "metal/abi/ShortConvolution.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/short_convolution_row.h"
#include "metal/kernels/common/softcapped_swiglu.h"
#include "metal/kernels/common/split_reduce.h"
#include "metal/kernels/common/verify_tree.h"

namespace {

constant constexpr half kNf4H[16] = {
    -2.73242h, -2.06836h, -1.61816h, -1.25586h, -0.942382h, -0.656738h, -0.387939h, -0.128418h,
     0.128418h, 0.387939h, 0.656738h, 0.942382h, 1.25586h,   1.61816h,   2.06836h,   2.73242h,
};

constant constexpr half kNf5H[32] = {
    -3.26172h, -2.69141h, -2.31836h, -2.02930h, -1.78809h, -1.57715h, -1.38770h, -1.21289h,
    -1.04980h, -0.895507h, -0.748046h, -0.605469h, -0.467285h, -0.331787h, -0.198364h, -0.065979h,
     0.065979h, 0.198364h, 0.331787h, 0.467285h, 0.605469h, 0.748046h, 0.895507h, 1.04980h,
     1.21289h,  1.38770h,  1.57715h,  1.78809h,  2.02930h,  2.31836h,  2.69141h,  3.26172h,
};

constant constexpr float kTrellisScale = 8.0f / 9.0f;
constant constexpr float kInvSqrt128 = 0.08838834764831845f;
constant constexpr float kInvSqrt8 = 0.35355339059327373f;

inline uint fshl32(uint hi, uint lo, uint shift) {
  return (hi << shift) | (lo >> (32u - shift));
}

__attribute__((always_inline)) inline ushort4 trellis_hash_s(ushort4 s0) {
  ushort4 h = (s0 ^ (s0 >> 8)) * ushort4(34997u);
  return (h ^ (h >> 7)) * ushort4(56109u);
}

// Branchless, zero-UB 4 KB LUT decoder: bit-exact match to 128 KB exp_cb128k / vocab_cb128k.
__attribute__((always_inline)) inline half4 trellis_decode_lut4(ushort hs, const constant uint *lut4k) {
  const uint idx = uint((hs ^ (hs >> 9)) & 0x3FFu);
  const uint sh = uint(hs >> 14) << 3;
  const uint raw = lut4k[idx];
  const uint rot = (raw >> sh) | (raw << ((32u - sh) & 31u));
  const half4 w = half4(as_type<char4>(rot)) * 0.03125h; // exact 1/32 power of 2
  const ushort4 sm = ushort4((hs & 0x0400u) << 5, (hs & 0x0800u) << 4,
                             (hs & 0x1000u) << 3, (hs & 0x2000u) << 2);
  return as_type<half4>(as_type<ushort4>(w) ^ sm);
}

__attribute__((always_inline)) inline half4 trellis_decode_lut4_tg(ushort hs, threadgroup const uint *lut4k) {
  const uint idx = uint((hs ^ (hs >> 9)) & 0x3FFu);
  const uint sh = uint(hs >> 14) << 3;
  const uint raw = lut4k[idx];
  const uint rot = (raw >> sh) | (raw << ((32u - sh) & 31u));
  const half4 w = half4(as_type<char4>(rot)) * 0.03125h;
  const ushort4 sm = ushort4((hs & 0x0400u) << 5, (hs & 0x0800u) << 4,
                             (hs & 0x1000u) << 3, (hs & 0x2000u) << 2);
  return as_type<half4>(as_type<ushort4>(w) ^ sm);
}

__attribute__((always_inline)) inline void trellis_store4_lut4(ushort4 s0, const constant uint *lut4k,
                                                               threadgroup half4 *dst) {
  const ushort4 h = trellis_hash_s(s0);
  dst[0] = trellis_decode_lut4(h.x, lut4k);
  dst[1] = trellis_decode_lut4(h.y, lut4k);
  dst[2] = trellis_decode_lut4(h.z, lut4k);
  dst[3] = trellis_decode_lut4(h.w, lut4k);
}

__attribute__((always_inline)) inline void trellis_store4_lut4_tg(ushort4 s0, threadgroup const uint *lut4k,
                                                                  threadgroup half4 *dst) {
  const ushort4 h = trellis_hash_s(s0);
  dst[0] = trellis_decode_lut4_tg(h.x, lut4k);
  dst[1] = trellis_decode_lut4_tg(h.y, lut4k);
  dst[2] = trellis_decode_lut4_tg(h.z, lut4k);
  dst[3] = trellis_decode_lut4_tg(h.w, lut4k);
}

template <typename Emit>
__attribute__((always_inline)) inline void trellis_walk_chunk_576_grp(const device uchar *chunk, uint r, uint lane,
                                                                      Emit emit_group) {
  if (r == 4u) {
    const device uint2 *p = reinterpret_cast<const device uint2 *>(chunk);
    uint prev = p[256u + lane].y;
    for (uint g = 0u; g < 9u; ++g) {
      uint2 v = p[g * 32u + lane];
      uint a = v.x, b = v.y;
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 4u)), ushort(fshl32(prev, a, 8u)),
                           ushort(fshl32(prev, a, 12u)), ushort(a >> 16));
      ushort4 s1 = ushort4(ushort(a >> 12), ushort(a >> 8), ushort(a >> 4), ushort(a));
      ushort4 s2 = ushort4(ushort(fshl32(a, b, 4u)), ushort(fshl32(a, b, 8u)),
                           ushort(fshl32(a, b, 12u)), ushort(b >> 16));
      ushort4 s3 = ushort4(ushort(b >> 12), ushort(b >> 8), ushort(b >> 4), ushort(b));
      emit_group(g, s0, s1, s2, s3);
      prev = b;
    }
  } else if (r == 5u) {
    uint prev = uint(reinterpret_cast<const device ushort *>(chunk + 2816u)[lane]);
    for (uint g = 0u; g < 9u; ++g) {
      const device uchar *gp = chunk + g * 320u;
      uint2 v = reinterpret_cast<const device uint2 *>(gp)[lane];
      ushort w2s = reinterpret_cast<const device ushort *>(gp + 256u)[lane];
      uint a = v.x, b = v.y, c = uint(w2s);
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 5u)), ushort(fshl32(prev, a, 10u)),
                           ushort(fshl32(prev, a, 15u)), ushort(a >> 12));
      ushort4 s1 = ushort4(ushort(a >> 7), ushort(a >> 2),
                           ushort(fshl32(a, b, 3u)), ushort(fshl32(a, b, 8u)));
      ushort4 s2 = ushort4(ushort(fshl32(a, b, 13u)), ushort(b >> 14),
                           ushort(b >> 9), ushort(b >> 4));
      ushort4 s3 = ushort4(ushort((b << 1) | (c >> 15)), ushort((b << 6) | (c >> 10)),
                           ushort((b << 11) | (c >> 5)), w2s);
      emit_group(g, s0, s1, s2, s3);
      prev = c;
    }
  } else if (r == 6u) {
    uint prev = reinterpret_cast<const device uint *>(chunk + 3328u)[lane];
    for (uint g = 0u; g < 9u; ++g) {
      const device uchar *gp = chunk + g * 384u;
      uint2 v = reinterpret_cast<const device uint2 *>(gp)[lane];
      uint c = reinterpret_cast<const device uint *>(gp + 256u)[lane];
      uint a = v.x, b = v.y;
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 6u)), ushort(fshl32(prev, a, 12u)),
                           ushort(a >> 14), ushort(a >> 8));
      ushort4 s1 = ushort4(ushort(a >> 2), ushort(fshl32(a, b, 4u)),
                           ushort(fshl32(a, b, 10u)), ushort(b >> 16));
      ushort4 s2 = ushort4(ushort(b >> 10), ushort(b >> 4),
                           ushort(fshl32(b, c, 2u)), ushort(fshl32(b, c, 8u)));
      ushort4 s3 = ushort4(ushort(fshl32(b, c, 14u)), ushort(c >> 12),
                           ushort(c >> 6), ushort(c));
      emit_group(g, s0, s1, s2, s3);
      prev = c;
    }
  } else if (r == 7u) {
    uint prev = uint(reinterpret_cast<const device ushort *>(chunk + 3968u)[lane]);
    for (uint g = 0u; g < 9u; ++g) {
      const device uchar *gp = chunk + g * 448u;
      uint2 v = reinterpret_cast<const device uint2 *>(gp)[lane];
      uint c = reinterpret_cast<const device uint *>(gp + 256u)[lane];
      ushort d_s = reinterpret_cast<const device ushort *>(gp + 384u)[lane];
      uint a = v.x, b = v.y, d = uint(d_s);
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 7u)), ushort(fshl32(prev, a, 14u)),
                           ushort(a >> 11), ushort(a >> 4));
      ushort4 s1 = ushort4(ushort(fshl32(a, b, 3u)), ushort(fshl32(a, b, 10u)),
                           ushort(b >> 15), ushort(b >> 8));
      ushort4 s2 = ushort4(ushort(b >> 1), ushort(fshl32(b, c, 6u)),
                           ushort(fshl32(b, c, 13u)), ushort(c >> 12));
      ushort4 s3 = ushort4(ushort(c >> 5), ushort((c << 2) | (d >> 14)),
                           ushort((c << 9) | (d >> 7)), d_s);
      emit_group(g, s0, s1, s2, s3);
      prev = d;
    }
  } else { // r == 8u
    const device uint4 *p = reinterpret_cast<const device uint4 *>(chunk);
    uint prev = p[256u + lane].w;
    for (uint g = 0u; g < 9u; ++g) {
      uint4 v = p[g * 32u + lane];
      uint a = v.x, b = v.y, c = v.z, d = v.w;
      ushort4 s0 = ushort4(ushort(fshl32(prev, a, 8u)), ushort(a >> 16), ushort(a >> 8), ushort(a));
      ushort4 s1 = ushort4(ushort(fshl32(a, b, 8u)), ushort(b >> 16), ushort(b >> 8), ushort(b));
      ushort4 s2 = ushort4(ushort(fshl32(b, c, 8u)), ushort(c >> 16), ushort(c >> 8), ushort(c));
      ushort4 s3 = ushort4(ushort(fshl32(c, d, 8u)), ushort(d >> 16), ushort(d >> 8), ushort(d));
      emit_group(g, s0, s1, s2, s3);
      prev = d;
    }
  }
}

template <typename Acc4, typename XPtr>
__attribute__((always_inline)) inline void trellis_acc4_lut4_1r(thread Acc4 &a0, thread Acc4 &a1, ushort4 s0,
                                                                XPtr x_chunk, const constant uint *lut4k,
                                                                uint x_base) {
  const ushort4 h = trellis_hash_s(s0);
  a0 = fma(Acc4(trellis_decode_lut4(h.x, lut4k)), Acc4(x_chunk[x_base + 0u]), a0);
  a1 = fma(Acc4(trellis_decode_lut4(h.y, lut4k)), Acc4(x_chunk[x_base + 1u]), a1);
  a0 = fma(Acc4(trellis_decode_lut4(h.z, lut4k)), Acc4(x_chunk[x_base + 2u]), a0);
  a1 = fma(Acc4(trellis_decode_lut4(h.w, lut4k)), Acc4(x_chunk[x_base + 3u]), a1);
}

template <typename Acc4, typename XPtr>
__attribute__((always_inline)) inline float trellis_chunk_576_lut4_1r(const device uchar *chunk, uint r, uint lane,
                                                                      XPtr x_chunk, const constant uint *lut4k) {
  Acc4 a0 = Acc4(0), a1 = Acc4(0);
  trellis_walk_chunk_576_grp(chunk, r, lane,
                             [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                 __attribute__((always_inline)) {
                               trellis_acc4_lut4_1r<Acc4>(a0, a1, s0, x_chunk, lut4k, g * 16u + 0u);
                               trellis_acc4_lut4_1r<Acc4>(a0, a1, s1, x_chunk, lut4k, g * 16u + 4u);
                               trellis_acc4_lut4_1r<Acc4>(a0, a1, s2, x_chunk, lut4k, g * 16u + 8u);
                               trellis_acc4_lut4_1r<Acc4>(a0, a1, s3, x_chunk, lut4k, g * 16u + 12u);
                             });
  float4 sum = float4(a0) + float4(a1);
  return sum.x + sum.y + sum.z + sum.w;
}

template <typename Acc4, typename XPtr>
__attribute__((always_inline)) inline void trellis_acc4_lut4_2r(thread Acc4 &a0, thread Acc4 &a1, ushort4 s0,
                                                                XPtr xr0, XPtr xr1, const constant uint *lut4k,
                                                                uint x_off) {
  const ushort4 h = trellis_hash_s(s0);
  const Acc4 w0 = Acc4(trellis_decode_lut4(h.x, lut4k));
  const Acc4 w1 = Acc4(trellis_decode_lut4(h.y, lut4k));
  const Acc4 w2 = Acc4(trellis_decode_lut4(h.z, lut4k));
  const Acc4 w3 = Acc4(trellis_decode_lut4(h.w, lut4k));
  a0 = fma(w0, Acc4(xr0[x_off + 0u]), a0);
  a0 = fma(w1, Acc4(xr0[x_off + 1u]), a0);
  a0 = fma(w2, Acc4(xr0[x_off + 2u]), a0);
  a0 = fma(w3, Acc4(xr0[x_off + 3u]), a0);
  a1 = fma(w0, Acc4(xr1[x_off + 0u]), a1);
  a1 = fma(w1, Acc4(xr1[x_off + 1u]), a1);
  a1 = fma(w2, Acc4(xr1[x_off + 2u]), a1);
  a1 = fma(w3, Acc4(xr1[x_off + 3u]), a1);
}

template <typename Acc4, typename XPtr>
__attribute__((always_inline)) inline float2 trellis_chunk_576_lut4_2r(const device uchar *chunk, uint r, uint lane,
                                                                       XPtr xr0, XPtr xr1,
                                                                       const constant uint *lut4k) {
  Acc4 a0 = Acc4(0), a1 = Acc4(0);
  trellis_walk_chunk_576_grp(chunk, r, lane,
                             [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                 __attribute__((always_inline)) {
                               trellis_acc4_lut4_2r<Acc4>(a0, a1, s0, xr0, xr1, lut4k, g * 16u + 0u);
                               trellis_acc4_lut4_2r<Acc4>(a0, a1, s1, xr0, xr1, lut4k, g * 16u + 4u);
                               trellis_acc4_lut4_2r<Acc4>(a0, a1, s2, xr0, xr1, lut4k, g * 16u + 8u);
                               trellis_acc4_lut4_2r<Acc4>(a0, a1, s3, xr0, xr1, lut4k, g * 16u + 12u);
                             });
  float4 s0 = float4(a0), s1 = float4(a1);
  return float2(s0.x + s0.y + s0.z + s0.w, s1.x + s1.y + s1.z + s1.w);
}

template <typename XPtr>
__attribute__((always_inline)) inline void trellis_acc4_lut4_4r(thread half4 &a0, thread half4 &a1, thread half4 &a2,
                                                                thread half4 &a3, ushort4 s0, XPtr xr0, XPtr xr1,
                                                                XPtr xr2, XPtr xr3, const constant uint *lut4k,
                                                                uint x_off) {
  const ushort4 h = trellis_hash_s(s0);
  const half4 w0 = trellis_decode_lut4(h.x, lut4k);
  const half4 w1 = trellis_decode_lut4(h.y, lut4k);
  const half4 w2 = trellis_decode_lut4(h.z, lut4k);
  const half4 w3 = trellis_decode_lut4(h.w, lut4k);
  a0 = fma(w0, xr0[x_off + 0u], a0); a0 = fma(w1, xr0[x_off + 1u], a0);
  a0 = fma(w2, xr0[x_off + 2u], a0); a0 = fma(w3, xr0[x_off + 3u], a0);
  a1 = fma(w0, xr1[x_off + 0u], a1); a1 = fma(w1, xr1[x_off + 1u], a1);
  a1 = fma(w2, xr1[x_off + 2u], a1); a1 = fma(w3, xr1[x_off + 3u], a1);
  a2 = fma(w0, xr2[x_off + 0u], a2); a2 = fma(w1, xr2[x_off + 1u], a2);
  a2 = fma(w2, xr2[x_off + 2u], a2); a2 = fma(w3, xr2[x_off + 3u], a2);
  a3 = fma(w0, xr3[x_off + 0u], a3); a3 = fma(w1, xr3[x_off + 1u], a3);
  a3 = fma(w2, xr3[x_off + 2u], a3); a3 = fma(w3, xr3[x_off + 3u], a3);
}

inline float fwht32_lane(float v, uint lane) {
  for (ushort s = 1; s < 32; s <<= 1) {
    float other = simd_shuffle_xor(v, s);
    v = ((lane & s) == 0u) ? (v + other) : (other - v);
  }
  return v;
}

inline float fwht128_tg(float v, uint sg, uint lane, threadgroup float buf[4][32]) {
  v = fwht32_lane(v, lane);
  buf[sg][lane] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v0 = buf[0][lane], v1 = buf[1][lane], v2 = buf[2][lane], v3 = buf[3][lane];
  float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
  float r = (sg == 0u) ? (a0 + a2) : (sg == 1u) ? (a1 + a3) : (sg == 2u) ? (a0 - a2) : (a1 - a3);
  return r * kInvSqrt128;
}

inline float fwht256_tg(float v, uint sg, uint lane, threadgroup float buf[8][32]) {
  v = fwht32_lane(v, lane);
  buf[sg][lane] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float x0 = buf[0][lane], x1 = buf[1][lane], x2 = buf[2][lane], x3 = buf[3][lane];
  float x4 = buf[4][lane], x5 = buf[5][lane], x6 = buf[6][lane], x7 = buf[7][lane];
  float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
  float a4 = x4 + x5, a5 = x4 - x5, a6 = x6 + x7, a7 = x6 - x7;
  float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
  float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
  float r;
  switch (sg) {
  case 0u: r = b0 + b4; break;
  case 1u: r = b1 + b5; break;
  case 2u: r = b2 + b6; break;
  case 3u: r = b3 + b7; break;
  case 4u: r = b0 - b4; break;
  case 5u: r = b1 - b5; break;
  case 6u: r = b2 - b6; break;
  default: r = b3 - b7; break;
  }
  return r * 0.0625f;
}

__attribute__((always_inline)) inline void r51_2304_all9(const device bfloat *xr, const device float *signs,
                                                         const device float *q9, device half *dst, uint tid, uint sg,
                                                         uint lane, threadgroup float *sh_q9,
                                                         threadgroup float (&buf)[2][8][32]) {
  if (tid < 81u) sh_q9[tid] = q9[tid];
  float v[9];
#pragma unroll
  for (uint j = 0u; j < 9u; ++j) {
    const uint idx = j * 256u + tid;
    v[j] = signs[idx] * float(xr[idx]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint blk = 0u; blk < 9u; ++blk) {
    float acc = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) acc = fma(sh_q9[blk * 9u + j], v[j], acc);
    dst[blk * 256u + tid] = half(clamp(fwht256_tg(acc, sg, lane, buf[blk & 1u]), -65504.0f, 65504.0f));
  }
}

__attribute__((always_inline)) inline void stage_a_indirect(const device half4 *x_rot,
                                                            threadgroup const uint *tg_src_row,
                                                            uint row_stride_h4, uint k_h4, uint live, uint tile_m,
                                                            uint tid, threadgroup half *a_stage) {
  threadgroup half4 *a4 = reinterpret_cast<threadgroup half4 *>(a_stage);
  const uint total_h4 = tile_m * 16u;
  for (uint idx = tid; idx < total_h4; idx += 128u) {
    uint m = idx >> 4;
    uint q = idx & 15u;
    a4[idx] = (m < live) ? x_rot[ulong(tg_src_row[m]) * ulong(row_stride_h4) + ulong(k_h4 + q)] : half4(0.0h);
  }
}

template <ushort FragM, bool TwoFrags, typename StepFn, typename EpilogueFn>
__attribute__((always_inline)) inline void run_mpp_tile(threadgroup half *a_stage,
                                                        threadgroup half *b_own,
                                                        StepFn step_fn,
                                                        EpilogueFn epilogue_fn) {
  constexpr auto desc = matmul2d_descriptor(
      FragM, 32, 64, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> a0_t(
      a_stage, dextents<int, 2>{64, FragM}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> a1_t(
      a_stage + FragM * 64, dextents<int, 2>{64, FragM}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b_t(
      b_own, dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  auto a0_s = a0_t.template slice<64, FragM>(0, 0);
  auto a1_s = a1_t.template slice<64, FragM>(0, 0);
  auto b_s = b_t.template slice<64, 32>(0, 0);
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(a0_s), decltype(b_s), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(a1_s), decltype(b_s), float>();
#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    acc0[e] = 0.0f;
    if constexpr (TwoFrags) acc1[e] = 0.0f;
  }
  step_fn([&]() __attribute__((always_inline)) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(a0_s, b_s, acc0);
    if constexpr (TwoFrags) op.run(a1_s, b_s, acc1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  });
#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    if (!acc0.is_valid_element(e)) continue;
    auto idx = acc0.get_multidimensional_index(e);
    epilogue_fn(uint(idx[1]), uint(idx[0]), float(acc0[e]));
  }
  if constexpr (TwoFrags) {
#pragma unroll
    for (ushort e = 0; e < acc1.get_capacity(); ++e) {
      if (!acc1.is_valid_element(e)) continue;
      auto idx = acc1.get_multidimensional_index(e);
      epilogue_fn(FragM + uint(idx[1]), uint(idx[0]), float(acc1[e]));
    }
  }
}

template <typename StepFn, typename EpilogueFn>
__attribute__((always_inline)) inline void run_mpp_tile_db(threadgroup half *a_stage0,
                                                           threadgroup half *a_stage1,
                                                           threadgroup half *b_own,
                                                           StepFn step_fn,
                                                           EpilogueFn epilogue_fn) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 64, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> a0_p0(
      a_stage0, dextents<int, 2>{64, 16}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> a1_p0(
      a_stage0 + 16 * 64, dextents<int, 2>{64, 16}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> a0_p1(
      a_stage1, dextents<int, 2>{64, 16}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> a1_p1(
      a_stage1 + 16 * 64, dextents<int, 2>{64, 16}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> b_t(
      b_own, dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  auto s0_p0 = a0_p0.template slice<64, 16>(0, 0);
  auto s1_p0 = a1_p0.template slice<64, 16>(0, 0);
  auto s0_p1 = a0_p1.template slice<64, 16>(0, 0);
  auto s1_p1 = a1_p1.template slice<64, 16>(0, 0);
  auto b_s = b_t.template slice<64, 32>(0, 0);
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(s0_p0), decltype(b_s), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(s1_p0), decltype(b_s), float>();
#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    acc0[e] = 0.0f;
    acc1[e] = 0.0f;
  }
  step_fn([&](uint parity) __attribute__((always_inline)) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (parity == 0u) {
      op.run(s0_p0, b_s, acc0);
      op.run(s1_p0, b_s, acc1);
    } else {
      op.run(s0_p1, b_s, acc0);
      op.run(s1_p1, b_s, acc1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  });
#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) {
    if (!acc0.is_valid_element(e)) continue;
    auto idx = acc0.get_multidimensional_index(e);
    epilogue_fn(uint(idx[1]), uint(idx[0]), float(acc0[e]));
  }
#pragma unroll
  for (ushort e = 0; e < acc1.get_capacity(); ++e) {
    if (!acc1.is_valid_element(e)) continue;
    auto idx = acc1.get_multidimensional_index(e);
    epilogue_fn(16u + uint(idx[1]), uint(idx[0]), float(acc1[e]));
  }
}

__attribute__((always_inline)) inline void fv51_moe_gu_single_lut4(const device uchar *gu_pay, const device half *gu_al,
                                                                   const device uint4 *meta,
                                                                   const constant half4 *x_rot,
                                                                   const constant uint *exp_lut, device float *gu_out,
                                                                   uint row_blk, uint expert, uint route, uint row,
                                                                   uint tid, threadgroup float *red) {
  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint4 m = meta[expert];
  uint r = m.x;
  ulong off = ulong(m.z);
  const device uchar *chunk = gu_pay + off + (ulong(row_blk) * 4ul + ulong(sg)) * ulong(r * 576u);
  const constant half4 *x_chunk = x_rot + ulong(row) * 576ul + ulong(sg) * 144ul;
  red[tid] = trellis_chunk_576_lut4_1r<half4>(chunk, r, lane, x_chunk, exp_lut);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float sum = red[lane] + red[lane + 32u] + red[lane + 64u] + red[lane + 96u];
    uint col = row_blk * 32u + lane;
    float scale = float(gu_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale;
    gu_out[ulong(route) * 2304ul + ulong(col)] = sum * scale;
  }
}

__attribute__((always_inline)) inline void fv51_moe_dn_single_lut4(const device uchar *dn_pay, const device half *dn_al,
                                                                   const device uint4 *meta,
                                                                   const device uint *route_rows,
                                                                   const constant half4 *dn_rot,
                                                                   const constant uint *exp_lut,
                                                                   device bfloat *expert_out, uint row_blk, uint expert,
                                                                   uint route, uint tid, threadgroup float *red) {
  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint4 m = meta[expert];
  uint r = m.y;
  ulong off = ulong(m.w);
  const device uchar *chunk = dn_pay + off + (ulong(row_blk) * 2ul + ulong(sg)) * ulong(r * 576u);
  const constant half4 *x_chunk = dn_rot + ulong(route) * 288ul + ulong(sg) * 144ul;
  red[tid] = trellis_chunk_576_lut4_1r<float4>(chunk, r, lane, x_chunk, exp_lut);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float sum = red[lane] + red[lane + 32u];
    uint col = row_blk * 32u + lane;
    float scale = float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale;
    expert_out[ulong(route_rows[route]) * 2304ul + ulong(col)] = bfloat(sum * scale);
  }
}

template <uint DescOffset>
__attribute__((always_inline)) inline void fv51_moe_gu_2r_lut4_impl(const device uchar *gu_pay,
                                                                    const device half *gu_al,
                                                                    const device uint4 *meta,
                                                                    const device uint4 *moe_tiles,
                                                                    const device half4 *x_rot,
                                                                    const constant uint *exp_lut,
                                                                    device float *gu_out,
                                                                    constant Fv51MoeParams &p,
                                                                    uint tid, uint2 tg,
                                                                    threadgroup float2 (&red2)[4][32]) {
  uint total_routes = p.rows * p.routes_per_row;
  uint4 tile = moe_tiles[DescOffset + total_routes + tg.y];
  uint expert = tile.x, rt0 = tile.y, rt1 = tile.z;
  uint sg = tid >> 5, lane = tid & 31u;
  uint4 m = meta[expert];
  uint r = m.x;
  const device uchar *chunk = gu_pay + ulong(m.z) + (ulong(tg.x) * 4ul + ulong(sg)) * ulong(r * 576u);
  ulong sg_off = ulong(sg) * 144ul;
  float2 partial = trellis_chunk_576_lut4_2r<half4>(chunk, r, lane,
                                                    x_rot + ulong(rt0 / p.routes_per_row) * 576ul + sg_off,
                                                    x_rot + ulong(rt1 / p.routes_per_row) * 576ul + sg_off,
                                                    exp_lut);
  red2[sg][lane] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    uint col = tg.x * 32u + lane;
    float scale = float(gu_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale;
    float2 sum = (red2[0][lane] + red2[1][lane] + red2[2][lane] + red2[3][lane]) * scale;
    gu_out[ulong(rt0) * 2304ul + ulong(col)] = sum.x;
    gu_out[ulong(rt1) * 2304ul + ulong(col)] = sum.y;
  }
}

template <uint DescOffset>
__attribute__((always_inline)) inline void fv51_moe_dn_2r_lut4_impl(const device uchar *dn_pay,
                                                                    const device half *dn_al,
                                                                    const device uint4 *meta,
                                                                    const device uint4 *moe_tiles,
                                                                    const device uint *route_rows,
                                                                    const device half4 *dn_rot,
                                                                    const constant uint *exp_lut,
                                                                    device bfloat *expert_out,
                                                                    constant Fv51MoeParams &p,
                                                                    uint tid, uint2 tg,
                                                                    threadgroup float2 (&red2)[2][32]) {
  uint total_routes = p.rows * p.routes_per_row;
  uint4 tile = moe_tiles[DescOffset + total_routes + tg.y];
  uint expert = tile.x, rt0 = tile.y, rt1 = tile.z;
  uint sg = tid >> 5, lane = tid & 31u;
  uint4 m = meta[expert];
  uint r = m.y;
  const device uchar *chunk = dn_pay + ulong(m.w) + (ulong(tg.x) * 2ul + ulong(sg)) * ulong(r * 576u);
  ulong sg_off = ulong(sg) * 144ul;
  float2 partial = trellis_chunk_576_lut4_2r<float4>(chunk, r, lane,
                                                     dn_rot + ulong(rt0) * 288ul + sg_off,
                                                     dn_rot + ulong(rt1) * 288ul + sg_off,
                                                     exp_lut);
  red2[sg][lane] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    uint col = tg.x * 32u + lane;
    float scale = float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale;
    float2 sum = (red2[0][lane] + red2[1][lane]) * scale;
    expert_out[ulong(route_rows[rt0]) * 2304ul + ulong(col)] = bfloat(sum.x);
    expert_out[ulong(route_rows[rt1]) * 2304ul + ulong(col)] = bfloat(sum.y);
  }
}

template <bool UseTgLut>
__attribute__((always_inline)) inline void fv51_moe_gu_mpp_lut4_impl(const device uchar *gu_pay,
                                                                     const device half *gu_al,
                                                                     const device uint4 *meta,
                                                                     const device uint4 *moe_tiles,
                                                                     const device uint *sorted_routes,
                                                                     const device half4 *x_rot,
                                                                     const constant uint *exp_lut,
                                                                     device float *gu_out,
                                                                     constant Fv51MoeParams &p,
                                                                     uint tid, uint sg, uint lane, uint2 tg,
                                                                     threadgroup half (&a_stage)[2][32 * 64],
                                                                     threadgroup half (&b_stage)[4][32 * 64],
                                                                     threadgroup uint *tg_lut,
                                                                     threadgroup uint *tg_rt,
                                                                     threadgroup uint *tg_src_row) {
  const uint total_routes = p.rows * p.routes_per_row;
  const uint4 tile = moe_tiles[3u + 2u * total_routes + tg.y];
  const uint expert = tile.x;
  const uint rt_start = tile.y;
  const uint live = tile.z;
  const uint row_blk = tg.x * 4u + sg;
  const uint4 m = meta[expert];
  const uint r = m.x;
  const ulong off = ulong(m.z);

  if (tid < live) {
    const uint rt = sorted_routes[rt_start + tid];
    tg_rt[tid] = rt;
    tg_src_row[tid] = rt / p.routes_per_row;
  }
  if constexpr (UseTgLut) {
    for (uint i = tid; i < 1024u; i += 128u) tg_lut[i] = exp_lut[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup half *b_own = b_stage[sg];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_own) + lane * 16u;
  const uint tile_m = (live <= 8u) ? 8u : ((live <= 16u) ? 16u : 32u);

  auto decode4 = [&](ushort4 s0, threadgroup half4 *dst) __attribute__((always_inline)) {
    if constexpr (UseTgLut) trellis_store4_lut4_tg(s0, tg_lut, dst);
    else trellis_store4_lut4(s0, exp_lut, dst);
  };

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx >= live) return;
    const uint col = row_blk * 32u + c_local;
    const float scale = float(gu_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale;
    gu_out[ulong(tg_rt[m_idx]) * 2304ul + ulong(col)] = val * scale;
  };

  if (live > 16u) {
    auto step_db = [&](auto matmul_step) __attribute__((always_inline)) {
      uint step_idx = 0u;
      for (uint c = 0u; c < 4u; ++c) {
        const device uchar *chunk = gu_pay + off + (ulong(row_blk) * 4ul + ulong(c)) * ulong(r * 576u);
        trellis_walk_chunk_576_grp(chunk, r, lane,
                                   [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                       __attribute__((always_inline)) {
                                     const uint k_h4 = c * 144u + g * 16u;
                                     const uint parity = step_idx & 1u;
                                     stage_a_indirect(x_rot, tg_src_row, 576u, k_h4, live, 32u, tid, a_stage[parity]);
                                     decode4(s0, b4 + 0u);
                                     decode4(s1, b4 + 4u);
                                     decode4(s2, b4 + 8u);
                                     decode4(s3, b4 + 12u);
                                     matmul_step(parity);
                                     ++step_idx;
                                   });
      }
    };
    run_mpp_tile_db(a_stage[0], a_stage[1], b_own, step_db, epilogue);
  } else {
    auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint c = 0u; c < 4u; ++c) {
        const device uchar *chunk = gu_pay + off + (ulong(row_blk) * 4ul + ulong(c)) * ulong(r * 576u);
        trellis_walk_chunk_576_grp(chunk, r, lane,
                                   [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                       __attribute__((always_inline)) {
                                     const uint k_h4 = c * 144u + g * 16u;
                                     stage_a_indirect(x_rot, tg_src_row, 576u, k_h4, live, tile_m, tid, a_stage[0]);
                                     decode4(s0, b4 + 0u);
                                     decode4(s1, b4 + 4u);
                                     decode4(s2, b4 + 8u);
                                     decode4(s3, b4 + 12u);
                                     matmul_step();
                                   });
      }
    };
    if (live <= 8u) run_mpp_tile<8, false>(a_stage[0], b_own, step_fn, epilogue);
    else run_mpp_tile<16, false>(a_stage[0], b_own, step_fn, epilogue);
  }
}

template <bool UseTgLut>
__attribute__((always_inline)) inline void fv51_moe_dn_mpp_lut4_impl(const device uchar *dn_pay,
                                                                     const device half *dn_al,
                                                                     const device uint4 *meta,
                                                                     const device uint4 *moe_tiles,
                                                                     const device uint *sorted_routes,
                                                                     const device uint *route_rows,
                                                                     const device half4 *dn_rot,
                                                                     const constant uint *exp_lut,
                                                                     device bfloat *expert_out,
                                                                     constant Fv51MoeParams &p,
                                                                     uint tid, uint sg, uint lane, uint2 tg,
                                                                     threadgroup half (&a_stage)[2][32 * 64],
                                                                     threadgroup half (&b_stage)[4][32 * 64],
                                                                     threadgroup uint *tg_lut,
                                                                     threadgroup uint *tg_rt) {
  const uint total_routes = p.rows * p.routes_per_row;
  const uint4 tile = moe_tiles[3u + 2u * total_routes + tg.y];
  const uint expert = tile.x;
  const uint rt_start = tile.y;
  const uint live = tile.z;
  const uint row_blk = tg.x * 4u + sg;
  const uint4 m = meta[expert];
  const uint r = m.y;
  const ulong off = ulong(m.w);

  if (tid < live) tg_rt[tid] = sorted_routes[rt_start + tid];
  if constexpr (UseTgLut) {
    for (uint i = tid; i < 1024u; i += 128u) tg_lut[i] = exp_lut[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup half *b_own = b_stage[sg];
  threadgroup half4 *b4 = reinterpret_cast<threadgroup half4 *>(b_own) + lane * 16u;
  const uint tile_m = (live <= 8u) ? 8u : ((live <= 16u) ? 16u : 32u);

  auto decode4 = [&](ushort4 s0, threadgroup half4 *dst) __attribute__((always_inline)) {
    if constexpr (UseTgLut) trellis_store4_lut4_tg(s0, tg_lut, dst);
    else trellis_store4_lut4(s0, exp_lut, dst);
  };

  auto epilogue = [&](uint m_idx, uint c_local, float val) __attribute__((always_inline)) {
    if (m_idx >= live) return;
    const uint col = row_blk * 32u + c_local;
    const float scale = float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale;
    expert_out[ulong(route_rows[tg_rt[m_idx]]) * 2304ul + ulong(col)] = bfloat(val * scale);
  };

  if (live > 16u) {
    auto step_db = [&](auto matmul_step) __attribute__((always_inline)) {
      uint step_idx = 0u;
      for (uint c = 0u; c < 2u; ++c) {
        const device uchar *chunk = dn_pay + off + (ulong(row_blk) * 2ul + ulong(c)) * ulong(r * 576u);
        trellis_walk_chunk_576_grp(chunk, r, lane,
                                   [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                       __attribute__((always_inline)) {
                                     const uint k_h4 = c * 144u + g * 16u;
                                     const uint parity = step_idx & 1u;
                                     stage_a_indirect(dn_rot, tg_rt, 288u, k_h4, live, 32u, tid, a_stage[parity]);
                                     decode4(s0, b4 + 0u);
                                     decode4(s1, b4 + 4u);
                                     decode4(s2, b4 + 8u);
                                     decode4(s3, b4 + 12u);
                                     matmul_step(parity);
                                     ++step_idx;
                                   });
      }
    };
    run_mpp_tile_db(a_stage[0], a_stage[1], b_own, step_db, epilogue);
  } else {
    auto step_fn = [&](auto matmul_step) __attribute__((always_inline)) {
      for (uint c = 0u; c < 2u; ++c) {
        const device uchar *chunk = dn_pay + off + (ulong(row_blk) * 2ul + ulong(c)) * ulong(r * 576u);
        trellis_walk_chunk_576_grp(chunk, r, lane,
                                   [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                       __attribute__((always_inline)) {
                                     const uint k_h4 = c * 144u + g * 16u;
                                     stage_a_indirect(dn_rot, tg_rt, 288u, k_h4, live, tile_m, tid, a_stage[0]);
                                     decode4(s0, b4 + 0u);
                                     decode4(s1, b4 + 4u);
                                     decode4(s2, b4 + 8u);
                                     decode4(s3, b4 + 12u);
                                     matmul_step();
                                   });
      }
    };
    if (live <= 8u) run_mpp_tile<8, false>(a_stage[0], b_own, step_fn, epilogue);
    else run_mpp_tile<16, false>(a_stage[0], b_own, step_fn, epilogue);
  }
}

} // namespace

// ============================================================================
// Part A: 4 KB L1-locked Trellis LUT kernels
// ============================================================================
kernel void fv51_moe_gu_lut4k(const device uchar *gu_pay [[buffer(0)]],
                              const device half *gu_al [[buffer(1)]],
                              const device uint4 *meta [[buffer(2)]],
                              const device uint *selected_experts [[buffer(3)]],
                              const constant half4 *x_rot [[buffer(4)]],
                              const constant uint *exp_lut [[buffer(5)]],
                              device float *gu_out [[buffer(6)]],
                              constant Fv51MoeParams &p [[buffer(7)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  uint route = tg.y;
  if (route >= p.rows * p.routes_per_row) return;
  threadgroup float red[128];
  fv51_moe_gu_single_lut4(gu_pay, gu_al, meta, x_rot, exp_lut, gu_out, tg.x, selected_experts[route], route,
                          route / p.routes_per_row, tid, red);
}

kernel void fv51_moe_dn_lut4k(const device uchar *dn_pay [[buffer(0)]],
                              const device half *dn_al [[buffer(1)]],
                              const device uint4 *meta [[buffer(2)]],
                              const device uint *selected_experts [[buffer(3)]],
                              const device uint *route_rows [[buffer(4)]],
                              const constant half4 *dn_rot [[buffer(5)]],
                              const constant uint *exp_lut [[buffer(6)]],
                              device bfloat *expert_out [[buffer(7)]],
                              constant Fv51MoeParams &p [[buffer(8)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
  uint route = tg.y;
  if (route >= p.rows * p.routes_per_row) return;
  threadgroup float red[64];
  fv51_moe_dn_single_lut4(dn_pay, dn_al, meta, route_rows, dn_rot, exp_lut, expert_out, tg.x, selected_experts[route],
                          route, tid, red);
}

kernel void fv51_moe_gu_1r_lut4k_v1(const device uchar *gu_pay [[buffer(0)]], const device half *gu_al [[buffer(1)]],
                                    const device uint4 *meta [[buffer(2)]], const device uint4 *moe_tiles [[buffer(3)]],
                                    const constant half4 *x_rot [[buffer(4)]], const constant uint *exp_lut [[buffer(5)]],
                                    device float *gu_out [[buffer(6)]], constant Fv51MoeParams &p [[buffer(7)]],
                                    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  uint4 tile = moe_tiles[2u + tg.y];
  threadgroup float red[128];
  fv51_moe_gu_single_lut4(gu_pay, gu_al, meta, x_rot, exp_lut, gu_out, tg.x, tile.x, tile.y,
                          tile.y / p.routes_per_row, tid, red);
}

kernel void fv51_moe_gu_1r_lut4k_v2(const device uchar *gu_pay [[buffer(0)]], const device half *gu_al [[buffer(1)]],
                                    const device uint4 *meta [[buffer(2)]], const device uint4 *moe_tiles [[buffer(3)]],
                                    const constant half4 *x_rot [[buffer(4)]], const constant uint *exp_lut [[buffer(5)]],
                                    device float *gu_out [[buffer(6)]], constant Fv51MoeParams &p [[buffer(7)]],
                                    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  uint4 tile = moe_tiles[3u + tg.y];
  threadgroup float red[128];
  fv51_moe_gu_single_lut4(gu_pay, gu_al, meta, x_rot, exp_lut, gu_out, tg.x, tile.x, tile.y,
                          tile.y / p.routes_per_row, tid, red);
}

kernel void fv51_moe_gu_2r_lut4k_v1(const device uchar *gu_pay [[buffer(0)]], const device half *gu_al [[buffer(1)]],
                                    const device uint4 *meta [[buffer(2)]], const device uint4 *moe_tiles [[buffer(3)]],
                                    const device half4 *x_rot [[buffer(4)]], const constant uint *exp_lut [[buffer(5)]],
                                    device float *gu_out [[buffer(6)]], constant Fv51MoeParams &p [[buffer(7)]],
                                    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float2 red2[4][32];
  fv51_moe_gu_2r_lut4_impl<2u>(gu_pay, gu_al, meta, moe_tiles, x_rot, exp_lut, gu_out, p, tid, tg, red2);
}

kernel void fv51_moe_gu_2r_lut4k_v2(const device uchar *gu_pay [[buffer(0)]], const device half *gu_al [[buffer(1)]],
                                    const device uint4 *meta [[buffer(2)]], const device uint4 *moe_tiles [[buffer(3)]],
                                    const device half4 *x_rot [[buffer(4)]], const constant uint *exp_lut [[buffer(5)]],
                                    device float *gu_out [[buffer(6)]], constant Fv51MoeParams &p [[buffer(7)]],
                                    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float2 red2[4][32];
  fv51_moe_gu_2r_lut4_impl<3u>(gu_pay, gu_al, meta, moe_tiles, x_rot, exp_lut, gu_out, p, tid, tg, red2);
}

kernel void fv51_moe_dn_1r_lut4k_v1(const device uchar *dn_pay [[buffer(0)]], const device half *dn_al [[buffer(1)]],
                                    const device uint4 *meta [[buffer(2)]], const device uint4 *moe_tiles [[buffer(3)]],
                                    const device uint *route_rows [[buffer(4)]], const constant half4 *dn_rot [[buffer(5)]],
                                    const constant uint *exp_lut [[buffer(6)]], device bfloat *expert_out [[buffer(7)]],
                                    constant Fv51MoeParams &p [[buffer(8)]],
                                    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  (void)p;
  uint4 tile = moe_tiles[2u + tg.y];
  threadgroup float red[64];
  fv51_moe_dn_single_lut4(dn_pay, dn_al, meta, route_rows, dn_rot, exp_lut, expert_out, tg.x, tile.x, tile.y, tid, red);
}

kernel void fv51_moe_dn_1r_lut4k_v2(const device uchar *dn_pay [[buffer(0)]], const device half *dn_al [[buffer(1)]],
                                    const device uint4 *meta [[buffer(2)]], const device uint4 *moe_tiles [[buffer(3)]],
                                    const device uint *route_rows [[buffer(4)]], const constant half4 *dn_rot [[buffer(5)]],
                                    const constant uint *exp_lut [[buffer(6)]], device bfloat *expert_out [[buffer(7)]],
                                    constant Fv51MoeParams &p [[buffer(8)]],
                                    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  (void)p;
  uint4 tile = moe_tiles[3u + tg.y];
  threadgroup float red[64];
  fv51_moe_dn_single_lut4(dn_pay, dn_al, meta, route_rows, dn_rot, exp_lut, expert_out, tg.x, tile.x, tile.y, tid, red);
}

kernel void fv51_moe_dn_2r_lut4k_v1(const device uchar *dn_pay [[buffer(0)]], const device half *dn_al [[buffer(1)]],
                                    const device uint4 *meta [[buffer(2)]], const device uint4 *moe_tiles [[buffer(3)]],
                                    const device uint *route_rows [[buffer(4)]], const device half4 *dn_rot [[buffer(5)]],
                                    const constant uint *exp_lut [[buffer(6)]], device bfloat *expert_out [[buffer(7)]],
                                    constant Fv51MoeParams &p [[buffer(8)]],
                                    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float2 red2[2][32];
  fv51_moe_dn_2r_lut4_impl<2u>(dn_pay, dn_al, meta, moe_tiles, route_rows, dn_rot, exp_lut, expert_out, p, tid, tg, red2);
}

kernel void fv51_moe_dn_2r_lut4k_v2(const device uchar *dn_pay [[buffer(0)]], const device half *dn_al [[buffer(1)]],
                                    const device uint4 *meta [[buffer(2)]], const device uint4 *moe_tiles [[buffer(3)]],
                                    const device uint *route_rows [[buffer(4)]], const device half4 *dn_rot [[buffer(5)]],
                                    const constant uint *exp_lut [[buffer(6)]], device bfloat *expert_out [[buffer(7)]],
                                    constant Fv51MoeParams &p [[buffer(8)]],
                                    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float2 red2[2][32];
  fv51_moe_dn_2r_lut4_impl<3u>(dn_pay, dn_al, meta, moe_tiles, route_rows, dn_rot, exp_lut, expert_out, p, tid, tg, red2);
}

kernel void fv51_moe_gu_mpp_lut4k(const device uchar *gu_pay [[buffer(0)]], const device half *gu_al [[buffer(1)]],
                                  const device uint4 *meta [[buffer(2)]], const device uint4 *moe_tiles [[buffer(3)]],
                                  const device uint *sorted_routes [[buffer(4)]], const device half4 *x_rot [[buffer(5)]],
                                  const constant uint *exp_lut [[buffer(6)]], device float *gu_out [[buffer(7)]],
                                  constant Fv51MoeParams &p [[buffer(8)]],
                                  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup half a_stage[2][32 * 64];
  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup uint tg_lut[1];
  threadgroup uint tg_rt[32];
  threadgroup uint tg_src_row[32];
  fv51_moe_gu_mpp_lut4_impl<false>(gu_pay, gu_al, meta, moe_tiles, sorted_routes, x_rot, exp_lut, gu_out, p, tid, sg, lane, tg,
                                   a_stage, b_stage, tg_lut, tg_rt, tg_src_row);
}

kernel void fv51_moe_gu_mpp_tglut(const device uchar *gu_pay [[buffer(0)]], const device half *gu_al [[buffer(1)]],
                                  const device uint4 *meta [[buffer(2)]], const device uint4 *moe_tiles [[buffer(3)]],
                                  const device uint *sorted_routes [[buffer(4)]], const device half4 *x_rot [[buffer(5)]],
                                  const constant uint *exp_lut [[buffer(6)]], device float *gu_out [[buffer(7)]],
                                  constant Fv51MoeParams &p [[buffer(8)]],
                                  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup half a_stage[2][32 * 64];
  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup uint tg_lut[1024];
  threadgroup uint tg_rt[32];
  threadgroup uint tg_src_row[32];
  fv51_moe_gu_mpp_lut4_impl<true>(gu_pay, gu_al, meta, moe_tiles, sorted_routes, x_rot, exp_lut, gu_out, p, tid, sg, lane, tg,
                                  a_stage, b_stage, tg_lut, tg_rt, tg_src_row);
}

kernel void fv51_moe_dn_mpp_lut4k(const device uchar *dn_pay [[buffer(0)]], const device half *dn_al [[buffer(1)]],
                                  const device uint4 *meta [[buffer(2)]], const device uint4 *moe_tiles [[buffer(3)]],
                                  const device uint *sorted_routes [[buffer(4)]], const device uint *route_rows [[buffer(5)]],
                                  const device half4 *dn_rot [[buffer(6)]], const constant uint *exp_lut [[buffer(7)]],
                                  device bfloat *expert_out [[buffer(8)]], constant Fv51MoeParams &p [[buffer(9)]],
                                  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup half a_stage[2][32 * 64];
  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup uint tg_lut[1];
  threadgroup uint tg_rt[32];
  fv51_moe_dn_mpp_lut4_impl<false>(dn_pay, dn_al, meta, moe_tiles, sorted_routes, route_rows, dn_rot, exp_lut, expert_out, p, tid, sg, lane, tg,
                                   a_stage, b_stage, tg_lut, tg_rt);
}

kernel void fv51_moe_dn_mpp_tglut(const device uchar *dn_pay [[buffer(0)]], const device half *dn_al [[buffer(1)]],
                                  const device uint4 *meta [[buffer(2)]], const device uint4 *moe_tiles [[buffer(3)]],
                                  const device uint *sorted_routes [[buffer(4)]], const device uint *route_rows [[buffer(5)]],
                                  const device half4 *dn_rot [[buffer(6)]], const constant uint *exp_lut [[buffer(7)]],
                                  device bfloat *expert_out [[buffer(8)]], constant Fv51MoeParams &p [[buffer(9)]],
                                  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup half a_stage[2][32 * 64];
  alignas(16) threadgroup half b_stage[4][32 * 64];
  threadgroup uint tg_lut[1024];
  threadgroup uint tg_rt[32];
  fv51_moe_dn_mpp_lut4_impl<true>(dn_pay, dn_al, meta, moe_tiles, sorted_routes, route_rows, dn_rot, exp_lut, expert_out, p, tid, sg, lane, tg,
                                  a_stage, b_stage, tg_lut, tg_rt);
}

kernel void fv51_lmhead_t3_trellis_lut4k(const device uchar *pay [[buffer(0)]],
                                         const device half *al [[buffer(1)]],
                                         const constant half4 *x_rot [[buffer(2)]],
                                         const constant uint *vocab_lut [[buffer(3)]],
                                         const device uint *inv_perm [[buffer(4)]],
                                         device float *logits [[buffer(5)]],
                                         constant Fv51LmHeadParams &p [[buffer(6)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x, row = tg.y;
  if (row >= p.rows) return;
  uint sg = tid >> 5, lane = tid & 31u;
  const device uchar *chunk = pay + (ulong(row_blk) * 4ul + ulong(sg)) * 4608ul;
  const constant half4 *x_chunk = x_rot + ulong(row) * 576ul + ulong(sg) * 144ul;
  threadgroup float red[128];
  red[tid] = trellis_chunk_576_lut4_1r<half4>(chunk, 8u, lane, x_chunk, vocab_lut);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float sum = red[lane] + red[lane + 32u] + red[lane + 64u] + red[lane + 96u];
    uint i = row_blk * 32u + lane;
    if (i < p.tier_rows) {
      float scale = float(al[i]) * kTrellisScale;
      uint tok = inv_perm[p.perm_offset + i];
      logits[ulong(row) * ulong(p.vocab_stride) + ulong(tok)] = sum * scale;
    }
  }
}

kernel void fv51_lmhead_t3_trellis_m_lut4k(const device uchar *pay [[buffer(0)]],
                                           const device half *al [[buffer(1)]],
                                           const constant half4 *x_rot [[buffer(2)]],
                                           const constant uint *vocab_lut [[buffer(3)]],
                                           const device uint *inv_perm [[buffer(4)]],
                                           device float *logits [[buffer(5)]],
                                           constant Fv51LmHeadParams &p [[buffer(6)]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint2 tg [[threadgroup_position_in_grid]]) {
  uint row_blk = tg.x, row_base = tg.y * 4u;
  if (row_base >= p.rows) return;
  uint last = p.rows - 1u;
  uint sg = tid >> 5, lane = tid & 31u;
  const device uchar *chunk = pay + (ulong(row_blk) * 4ul + ulong(sg)) * 4608ul;
  ulong sg_off = ulong(sg) * 144ul;
  const constant half4 *xr0 = x_rot + ulong(row_base) * 576ul + sg_off;
  const constant half4 *xr1 = x_rot + ulong(min(row_base + 1u, last)) * 576ul + sg_off;
  const constant half4 *xr2 = x_rot + ulong(min(row_base + 2u, last)) * 576ul + sg_off;
  const constant half4 *xr3 = x_rot + ulong(min(row_base + 3u, last)) * 576ul + sg_off;
  half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h), a3 = half4(0.0h);
  const device uint4 *pw = reinterpret_cast<const device uint4 *>(chunk);
  uint prev = pw[256u + lane].w;
  for (uint g = 0u; g < 9u; ++g) {
    uint4 v = pw[g * 32u + lane];
    uint a = v.x, b = v.y, c = v.z, d = v.w;
    ushort4 s0 = ushort4(ushort(fshl32(prev, a, 8u)), ushort(a >> 16), ushort(a >> 8), ushort(a));
    ushort4 s1 = ushort4(ushort(fshl32(a, b, 8u)), ushort(b >> 16), ushort(b >> 8), ushort(b));
    ushort4 s2 = ushort4(ushort(fshl32(b, c, 8u)), ushort(c >> 16), ushort(c >> 8), ushort(c));
    ushort4 s3 = ushort4(ushort(fshl32(c, d, 8u)), ushort(d >> 16), ushort(d >> 8), ushort(d));
    trellis_acc4_lut4_4r(a0, a1, a2, a3, s0, xr0, xr1, xr2, xr3, vocab_lut, g * 16u + 0u);
    trellis_acc4_lut4_4r(a0, a1, a2, a3, s1, xr0, xr1, xr2, xr3, vocab_lut, g * 16u + 4u);
    trellis_acc4_lut4_4r(a0, a1, a2, a3, s2, xr0, xr1, xr2, xr3, vocab_lut, g * 16u + 8u);
    trellis_acc4_lut4_4r(a0, a1, a2, a3, s3, xr0, xr1, xr2, xr3, vocab_lut, g * 16u + 12u);
    prev = d;
  }
  float4 s0 = float4(a0), s1 = float4(a1), s2 = float4(a2), s3 = float4(a3);
  threadgroup float4 red[4][32];
  red[sg][lane] = float4(s0.x + s0.y + s0.z + s0.w,
                         s1.x + s1.y + s1.z + s1.w,
                         s2.x + s2.y + s2.z + s2.w,
                         s3.x + s3.y + s3.z + s3.w);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    uint i = row_blk * 32u + lane;
    if (i < p.tier_rows) {
      float scale = float(al[i]) * kTrellisScale;
      uint tok = inv_perm[p.perm_offset + i];
      float4 sum = (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]) * scale;
      logits[ulong(row_base + 0u) * ulong(p.vocab_stride) + ulong(tok)] = sum.x;
      if (row_base + 1u < p.rows) logits[ulong(row_base + 1u) * ulong(p.vocab_stride) + ulong(tok)] = sum.y;
      if (row_base + 2u < p.rows) logits[ulong(row_base + 2u) * ulong(p.vocab_stride) + ulong(tok)] = sum.z;
      if (row_base + 3u < p.rows) logits[ulong(row_base + 3u) * ulong(p.vocab_stride) + ulong(tok)] = sum.w;
    }
  }
}

// ============================================================================
// Part B: Single-read multi-block SwiGLU+R51 and R51-2304/3072 (8x-9x less traffic)
// ============================================================================
kernel void fv51_moe_swiglu_r51_v2(const device float *gu_in [[buffer(0)]],
                                   const device float *dn_signs [[buffer(1)]],
                                   const device float *dn_q9 [[buffer(2)]],
                                   device half *dn_rot [[buffer(3)]],
                                   constant Fv51MoeParams &p [[buffer(4)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint route [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  if (route >= p.rows * p.routes_per_row) return;
  threadgroup float sh_q9[81];
  threadgroup float buf[2][4][32];
  if (tid < 81u) sh_q9[tid] = dn_q9[tid];
  const device float *gr = gu_in + ulong(route) * 2304ul;
  float act[9];
#pragma unroll
  for (uint j = 0u; j < 9u; ++j) {
    const uint idx = j * 128u + tid;
    act[j] = dn_signs[idx] * SoftcappedSwiglu<4, 25>::value(gr[idx + 1152u], gr[idx]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint blk = 0u; blk < 9u; ++blk) {
    float acc = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) acc = fma(sh_q9[blk * 9u + j], act[j], acc);
    dn_rot[ulong(route) * 1152ul + blk * 128u + tid] =
        half(clamp(fwht128_tg(acc, sg, lane, buf[blk & 1u]), -65504.0f, 65504.0f));
  }
}

kernel void fv51_r51_qkv_2304_v2(const device bfloat *x0 [[buffer(0)]],
                                 const device bfloat *x1 [[buffer(1)]],
                                 const device bfloat *x2 [[buffer(2)]],
                                 const device float *signs [[buffer(3)]],
                                 const device float *q9 [[buffer(4)]],
                                 device half *x_rot [[buffer(5)]],
                                 const device half *eora_b [[buffer(6)]],
                                 device float *eora_t [[buffer(7)]],
                                 const device float *sink_w [[buffer(8)]],
                                 device bfloat *full_packed [[buffer(9)]],
                                 constant Fv51R51Params &p [[buffer(10)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y;
  if (row >= p.rows) return;
  const bool do1 = (p.width & 1u) != 0u;
  const bool do2 = (p.width & 2u) != 0u;
  const uint num_slots = 1u + (do1 ? 1u : 0u) + (do2 ? 1u : 0u);
  if (tg.x < num_slots) {
    const device bfloat *src = (tg.x == 0u) ? x0 : ((tg.x == 1u && do1) ? x1 : x2);
    const uint dst_slot = (tg.x == 0u) ? 0u : ((tg.x == 1u && do1) ? 1u : 2u);
    threadgroup float sh_q9[81];
    threadgroup float buf[2][8][32];
    r51_2304_all9(src + ulong(row) * 2304ul, signs, q9,
                  x_rot + ulong(dst_slot * p.rows + row) * 2304ul, tid, sg, lane, sh_q9, buf);
    return;
  }

  const device bfloat4 *xr4 = reinterpret_cast<const device bfloat4 *>(x0 + ulong(row) * 2304ul);
  const uint eora_end = num_slots + (p.has_eora ? 32u : 0u);
  if (tg.x < eora_end) {
    const uint r = tg.x - num_slots;
    const device half4 *br4 = reinterpret_cast<const device half4 *>(eora_b + ulong(r) * 2304ul);
    float4 acc4 = float4(0.0f);
    for (uint k = tid; k < 576u; k += 256u) acc4 = fma(float4(br4[k]), float4(xr4[k]), acc4);
    float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      eora_t[ulong(row) * 32ul + ulong(r)] =
          red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    }
    return;
  }

  const uint h = tg.x - eora_end;
  const device float4 *wr4 = reinterpret_cast<const device float4 *>(sink_w + ulong(h) * 2304ul);
  float4 acc4 = float4(0.0f);
  for (uint k = tid; k < 576u; k += 256u) acc4 = fma(wr4[k], float4(xr4[k]), acc4);
  float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
  threadgroup float red[8];
  if (lane == 0u) red[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float total = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    full_packed[ulong(row) * ulong(p.full_stride) + 6528ul + ulong(h)] = bfloat(total);
  }
}

kernel void fv51_moe_r51_and_router_v2(const device bfloat *x [[buffer(0)]],
                                       const device float *signs [[buffer(1)]],
                                       const device float *q9 [[buffer(2)]],
                                       device half *x_rot [[buffer(3)]],
                                       const device bfloat *router_w [[buffer(4)]],
                                       device float *scores [[buffer(5)]],
                                       constant Fv51R51Params &p [[buffer(6)]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y;
  if (row >= p.rows) return;
  const device bfloat *xr = x + ulong(row) * 2304ul;
  if (tg.x == 0u) {
    threadgroup float sh_q9[81];
    threadgroup float buf[2][8][32];
    r51_2304_all9(xr, signs, q9, x_rot + ulong(row) * 2304ul, tid, sg, lane, sh_q9, buf);
    return;
  }
  const uint expert = (tg.x - 1u) * 8u + sg;
  const device bfloat4 *wr4 = reinterpret_cast<const device bfloat4 *>(router_w + ulong(expert) * 2304ul);
  const device bfloat4 *xr4 = reinterpret_cast<const device bfloat4 *>(xr);
  float4 acc4 = float4(0.0f);
  for (uint k = lane; k < 576u; k += 32u) acc4 = fma(float4(wr4[k]), float4(xr4[k]), acc4);
  float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
  if (lane == 0u) scores[ulong(row) * 128ul + ulong(expert)] = acc;
}

kernel void fv51_r51_3072_v2(const device bfloat *x [[buffer(0)]],
                             const device float *signs [[buffer(1)]],
                             const device float *q3 [[buffer(2)]],
                             device half *x_rot [[buffer(3)]],
                             const device half *eora_b [[buffer(4)]],
                             device float *eora_t [[buffer(5)]],
                             constant Fv51R51Params &p [[buffer(6)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y;
  if (row >= p.rows) return;
  const device bfloat *xr = x + ulong(row) * 3072ul;
  if (tg.x < 3u) {
    const uint g_out = tg.x;
    const float q0 = q3[g_out * 3u + 0u];
    const float q1 = q3[g_out * 3u + 1u];
    const float q2 = q3[g_out * 3u + 2u];
    float w[8];
#pragma unroll
    for (uint h = 0u; h < 8u; ++h) {
      const uint i0 = (0u * 8u + h) * 128u + tid;
      const uint i1 = (1u * 8u + h) * 128u + tid;
      const uint i2 = (2u * 8u + h) * 128u + tid;
      w[h] = fma(q0, float(xr[i0]) * signs[i0],
                 fma(q1, float(xr[i1]) * signs[i1], q2 * float(xr[i2]) * signs[i2]));
    }
    // Exact 8-point FWHT in registers (matches (-1)^popcount(h_out & h) * kInvSqrt8).
    float a0 = w[0] + w[1], a1 = w[0] - w[1], a2 = w[2] + w[3], a3 = w[2] - w[3];
    float a4 = w[4] + w[5], a5 = w[4] - w[5], a6 = w[6] + w[7], a7 = w[6] - w[7];
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    w[0] = (b0 + b4) * kInvSqrt8; w[1] = (b1 + b5) * kInvSqrt8;
    w[2] = (b2 + b6) * kInvSqrt8; w[3] = (b3 + b7) * kInvSqrt8;
    w[4] = (b0 - b4) * kInvSqrt8; w[5] = (b1 - b5) * kInvSqrt8;
    w[6] = (b2 - b6) * kInvSqrt8; w[7] = (b3 - b7) * kInvSqrt8;

    threadgroup float buf[2][4][32];
#pragma unroll
    for (uint h_out = 0u; h_out < 8u; ++h_out) {
      const float out_v = fwht128_tg(w[h_out], sg, lane, buf[h_out & 1u]);
      x_rot[ulong(row) * 3072ul + (g_out * 8u + h_out) * 128u + tid] =
          half(clamp(out_v, -65504.0f, 65504.0f));
    }
    return;
  }

  const uint r = tg.x - 3u;
  const device half4 *br4 = reinterpret_cast<const device half4 *>(eora_b + ulong(r) * 3072ul);
  const device bfloat4 *xr4 = reinterpret_cast<const device bfloat4 *>(xr);
  float4 acc4 = float4(0.0f);
  for (uint k = tid; k < 768u; k += 128u) acc4 = fma(float4(br4[k]), float4(xr4[k]), acc4);
  float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
  threadgroup float red[4];
  if (lane == 0u) red[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) eora_t[ulong(row) * 32ul + ulong(r)] = red[0] + red[1] + red[2] + red[3];
}

// ============================================================================
// Part C: M=1 single-step decode fusions & k128 bandwidth tuning
// ============================================================================
kernel void fv51_moe_r51_router_topk_m1(const device bfloat *x [[buffer(0)]],
                                        const device float *signs [[buffer(1)]],
                                        const device float *q9 [[buffer(2)]],
                                        device half *x_rot [[buffer(3)]],
                                        const device bfloat *router_w [[buffer(4)]],
                                        device coherent(device) float *scores [[buffer(5)]],
                                        const device float *bias [[buffer(6)]],
                                        device uint *selected [[buffer(7)]],
                                        device float *routing_weights [[buffer(8)]],
                                        device uint *route_rows [[buffer(9)]],
                                        device atomic_uint *counter [[buffer(10)]],
                                        constant Fv51R51Params &p [[buffer(11)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint tg [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  (void)p;
  if (tg < 9u) {
    threadgroup float buf[8][32];
    float acc = 0.0f;
    for (uint j = 0u; j < 9u; ++j) {
      const uint idx = j * 256u + tid;
      acc = fma(q9[tg * 9u + j], signs[idx] * float(x[idx]), acc);
    }
    x_rot[tg * 256u + tid] = half(clamp(fwht256_tg(acc, sg, lane, buf), -65504.0f, 65504.0f));
    return;
  }

  const uint expert = (tg - 9u) * 8u + sg;
  const device bfloat4 *wr4 = reinterpret_cast<const device bfloat4 *>(router_w + ulong(expert) * 2304ul);
  const device bfloat4 *xr4 = reinterpret_cast<const device bfloat4 *>(x);
  float4 acc4 = float4(0.0f);
  for (uint k = lane; k < 576u; k += 32u) acc4 = fma(float4(wr4[k]), float4(xr4[k]), acc4);
  float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
  if (lane == 0u) scores[expert] = acc;

  threadgroup uint arrival;
  if (!split_arrive_last(counter, 16u, tid, &arrival)) return;

  threadgroup float sh_ranked[128];
  threadgroup float sh_sig[128];
  if (tid < 128u) {
    const float logit = scores[tid];
    const float sig = splash_sigmoid(logit);
    sh_sig[tid] = sig;
    sh_ranked[tid] = sig + bias[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float ls[4];
    for (uint s = 0u; s < 4u; ++s) ls[s] = sh_ranked[lane + s * 32u];
    threadgroup float ordered[8];
    for (uint rank = 0u; rank < 8u; ++rank) {
      float best = -INFINITY;
      uint best_s = 0u;
      for (uint s = 0u; s < 4u; ++s) {
        if (ls[s] > best) { best = ls[s]; best_s = s; }
      }
      const float row_best = simd_max(best);
      const uint cand = (best == row_best) ? (lane + best_s * 32u) : 0xFFFFFFFFu;
      uint winner = simd_min(cand);
      if (winner >= 128u) winner = rank;
      if (cand == winner) ls[best_s] = -INFINITY;
      if (lane == 0u) {
        ordered[rank] = sh_sig[winner];
        selected[rank] = winner;
        route_rows[rank] = rank;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8u) {
      const float denom = ordered[0] + ordered[1] + ordered[2] + ordered[3] +
                          ordered[4] + ordered[5] + ordered[6] + ordered[7];
      routing_weights[lane] = (ordered[lane] / (denom + 1e-20f)) * 8.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  split_release(counter, tid);
}

// Fused M=1 single-lane MoE down (8 active experts) + weighted combine + 4-tap short convolution + tape write.
// Grid: (72, 1, 1), TG: (256, 1, 1) (sg = 0..7 = active expert slot, lane = 0..31 = col in 32-col block).
kernel void fv51_moe_dn_combine_conv_m1(const device uchar *dn_pay [[buffer(0)]],
                                        const device half *dn_al [[buffer(1)]],
                                        const device uint4 *meta [[buffer(2)]],
                                        const device uint *selected_experts [[buffer(3)]],
                                        const device float *routing_weights [[buffer(4)]],
                                        const constant half4 *dn_rot [[buffer(5)]],
                                        const constant uint *exp_lut [[buffer(6)]],
                                        const device bfloat *combine_residual [[buffer(7)]],
                                        const device float *taps [[buffer(8)]],
                                        const device float *conv_residual [[buffer(9)]],
                                        device bfloat *output [[buffer(10)]],
                                        const device SplashLaneRows *layout [[buffer(11)]],
                                        const device SplashTreeRow *tree [[buffer(12)]],
                                        device bfloat *tape [[buffer(13)]],
                                        constant MoeCombineConvolutionParams &params [[buffer(14)]],
                                        constant ulong *lanes [[buffer(15)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint row_blk [[threadgroup_position_in_grid]]) {
  constexpr int kStateRows = int(SHORT_CONVOLUTION_STATE_ROWS);
  constant ShortConvolutionParams &p = params.convolution;
  const SplashLaneRows rows = layout[0];
  if (rows.rows == 0u || ulong(rows.first) + rows.rows > p.rows) return;
  const uint col = row_blk * 32u + lane;
  const uint expert = selected_experts[sg];
  const uint4 m = meta[expert];
  const uint r = m.y;
  const ulong off = ulong(m.w);
  const device uchar *c0 = dn_pay + off + (ulong(row_blk) * 2ul + 0ul) * ulong(r * 576u);
  const device uchar *c1 = dn_pay + off + (ulong(row_blk) * 2ul + 1ul) * ulong(r * 576u);
  const constant half4 *xr = dn_rot + ulong(sg) * 288ul;
  // Accumulate in fp32 to protect against SoftcappedSwiglu<4,25> overflow.
  const float sum0 = trellis_chunk_576_lut4_1r<float4>(c0, r, lane, xr, exp_lut);
  const float sum1 = trellis_chunk_576_lut4_1r<float4>(c1, r, lane, xr + 144ul, exp_lut);
  const float scale = float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale;
  const bfloat exp_bf = bfloat((sum0 + sum1) * scale);

  threadgroup float red[8][32];
  red[sg][lane] = routing_weights[sg] * float(exp_bf);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 32u) {
    float acc = params.combine.residual ? float(combine_residual[ulong(rows.first) * p.channels + ulong(col)]) : 0.0f;
#pragma unroll
    for (uint slot = 0u; slot < 8u; ++slot) acc += red[slot][lane];
    const bfloat own = bfloat(acc);
    const uint packed = rows.first;
    const ulong column = p.state_column + ulong(col);
    tape[ulong(packed) * p.state_stride + column] = own;

    device const bfloat *state_in = splash_lane_buffer<const bfloat>(lanes, 0u);
    const auto at = [&](int t) -> bfloat {
      return t >= 0 ? own : state_in[ulong(kStateRows + t) * p.state_stride + column];
    };
    const uint path = tree[packed].ancestors;
    const int depth = int(tree[packed].depth);
    const auto back = [&](int k) { return at(short_convolution_back(path, depth, k)); };
    const float y = short_convolution_y(ShortConvolutionTaps<float>(taps, col), float4(0.0f), own, back(1), back(2),
                                        back(3), p.divisor);
    const ulong i = ulong(packed) * p.channels + ulong(col);
    output[i] = bfloat((p.residual ? conv_residual[i] : 0.0f) + y);
  }
}

// cb128k branchless-XOR fused M=1 MoE down + combine + short_conv (256-thread and 512-thread).
namespace {
__attribute__((always_inline)) inline ushort4 trellis_hash4_cb(ushort4 s0, thread ushort4 &h0) {
  h0 = (s0 ^ (s0 >> 8)) * ushort4(34997u);
  h0 = (h0 ^ (h0 >> 7)) * ushort4(56109u);
  ushort4 u0 = h0 ^ (h0 >> 9);
  return (u0 & ushort4(0x0FFFu)) | ((u0 >> 2) & ushort4(0x3000u));
}
__attribute__((always_inline)) inline float trellis_chunk_576_cb_f32(const device uchar *chunk, uint r, uint lane,
                                                                     const constant half4 *x_chunk,
                                                                     const constant half4 *cb128k) {
  float4 a0 = float4(0.0f), a1 = float4(0.0f);
  trellis_walk_chunk_576_grp(chunk, r, lane,
                             [&](uint g, ushort4 s0, ushort4 s1, ushort4 s2, ushort4 s3)
                                 __attribute__((always_inline)) {
                               auto do4 = [&](ushort4 s, uint xb) __attribute__((always_inline)) {
                                 ushort4 h;
                                 ushort4 idx = trellis_hash4_cb(s, h);
                                 half4 w0 = cb128k[idx.x], w1 = cb128k[idx.y], w2 = cb128k[idx.z], w3 = cb128k[idx.w];
                                 half4 x0 = as_type<half4>(as_type<ushort4>(x_chunk[xb + 0u]) ^ ushort4(0u, 0u, (h.x & 0x1000u) << 3, (h.x & 0x2000u) << 2));
                                 half4 x1 = as_type<half4>(as_type<ushort4>(x_chunk[xb + 1u]) ^ ushort4(0u, 0u, (h.y & 0x1000u) << 3, (h.y & 0x2000u) << 2));
                                 half4 x2 = as_type<half4>(as_type<ushort4>(x_chunk[xb + 2u]) ^ ushort4(0u, 0u, (h.z & 0x1000u) << 3, (h.z & 0x2000u) << 2));
                                 half4 x3 = as_type<half4>(as_type<ushort4>(x_chunk[xb + 3u]) ^ ushort4(0u, 0u, (h.w & 0x1000u) << 3, (h.w & 0x2000u) << 2));
                                 a0 = fma(float4(w0), float4(x0), a0); a1 = fma(float4(w1), float4(x1), a1);
                                 a0 = fma(float4(w2), float4(x2), a0); a1 = fma(float4(w3), float4(x3), a1);
                               };
                               do4(s0, g * 16u + 0u); do4(s1, g * 16u + 4u);
                               do4(s2, g * 16u + 8u); do4(s3, g * 16u + 12u);
                             });
  float4 sum = a0 + a1;
  return sum.x + sum.y + sum.z + sum.w;
}
} // namespace

kernel void fv51_moe_dn_combine_conv_m1_cb256(
    const device uchar *dn_pay [[buffer(0)]], const device half *dn_al [[buffer(1)]],
    const device uint4 *meta [[buffer(2)]], const device uint *selected_experts [[buffer(3)]],
    const device float *routing_weights [[buffer(4)]], const constant half4 *dn_rot [[buffer(5)]],
    const constant half4 *exp_cb128k [[buffer(6)]], const device bfloat *combine_residual [[buffer(7)]],
    const device float *taps [[buffer(8)]], const device float *conv_residual [[buffer(9)]],
    device bfloat *output [[buffer(10)]], const device SplashLaneRows *layout [[buffer(11)]],
    const device SplashTreeRow *tree [[buffer(12)]], device bfloat *tape [[buffer(13)]],
    constant MoeCombineConvolutionParams &params [[buffer(14)]], constant ulong *lanes [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint row_blk [[threadgroup_position_in_grid]]) {
  constexpr int kStateRows = int(SHORT_CONVOLUTION_STATE_ROWS);
  constant ShortConvolutionParams &p = params.convolution;
  const SplashLaneRows rows = layout[0];
  if (rows.rows == 0u || ulong(rows.first) + rows.rows > p.rows) return;
  const uint col = row_blk * 32u + lane;
  const uint expert = selected_experts[sg];
  const uint4 m = meta[expert];
  const uint r = m.y;
  const ulong off = ulong(m.w);
  const device uchar *c0 = dn_pay + off + (ulong(row_blk) * 2ul + 0ul) * ulong(r * 576u);
  const device uchar *c1 = dn_pay + off + (ulong(row_blk) * 2ul + 1ul) * ulong(r * 576u);
  const constant half4 *xr = dn_rot + ulong(sg) * 288ul;
  const float sum0 = trellis_chunk_576_cb_f32(c0, r, lane, xr, exp_cb128k);
  const float sum1 = trellis_chunk_576_cb_f32(c1, r, lane, xr + 144ul, exp_cb128k);
  const float scale = float(dn_al[ulong(expert) * 2304ul + ulong(col)]) * kTrellisScale;
  const bfloat exp_bf = bfloat((sum0 + sum1) * scale);
  threadgroup float red[8][32];
  red[sg][lane] = routing_weights[sg] * float(exp_bf);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float acc = params.combine.residual ? float(combine_residual[ulong(rows.first) * p.channels + ulong(col)]) : 0.0f;
#pragma unroll
    for (uint slot = 0u; slot < 8u; ++slot) acc += red[slot][lane];
    const bfloat own = bfloat(acc);
    const uint packed = rows.first;
    const ulong column = p.state_column + ulong(col);
    tape[ulong(packed) * p.state_stride + column] = own;
    device const bfloat *state_in = splash_lane_buffer<const bfloat>(lanes, 0u);
    const auto at = [&](int t) -> bfloat {
      return t >= 0 ? own : state_in[ulong(kStateRows + t) * p.state_stride + column];
    };
    const uint path = tree[packed].ancestors;
    const int depth = int(tree[packed].depth);
    const auto back = [&](int k) { return at(short_convolution_back(path, depth, k)); };
    const float y = short_convolution_y(ShortConvolutionTaps<float>(taps, col), float4(0.0f), own, back(1), back(2),
                                        back(3), p.divisor);
    const ulong i = ulong(packed) * p.channels + ulong(col);
    output[i] = bfloat((p.residual ? conv_residual[i] : 0.0f) + y);
  }
}

kernel void fv51_moe_dn_combine_conv_m1_cb512(
    const device uchar *dn_pay [[buffer(0)]], const device half *dn_al [[buffer(1)]],
    const device uint4 *meta [[buffer(2)]], const device uint *selected_experts [[buffer(3)]],
    const device float *routing_weights [[buffer(4)]], const constant half4 *dn_rot [[buffer(5)]],
    const constant half4 *exp_cb128k [[buffer(6)]], const device bfloat *combine_residual [[buffer(7)]],
    const device float *taps [[buffer(8)]], const device float *conv_residual [[buffer(9)]],
    device bfloat *output [[buffer(10)]], const device SplashLaneRows *layout [[buffer(11)]],
    const device SplashTreeRow *tree [[buffer(12)]], device bfloat *tape [[buffer(13)]],
    constant MoeCombineConvolutionParams &params [[buffer(14)]], constant ulong *lanes [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint row_blk [[threadgroup_position_in_grid]]) {
  constexpr int kStateRows = int(SHORT_CONVOLUTION_STATE_ROWS);
  constant ShortConvolutionParams &p = params.convolution;
  const SplashLaneRows rows = layout[0];
  if (rows.rows == 0u || ulong(rows.first) + rows.rows > p.rows) return;
  const uint col = row_blk * 32u + lane;
  const uint slot = sg >> 1, ch = sg & 1u;
  const uint expert = selected_experts[slot];
  const uint4 m = meta[expert];
  const uint r = m.y;
  const device uchar *chunk = dn_pay + ulong(m.w) + (ulong(row_blk) * 2ul + ulong(ch)) * ulong(r * 576u);
  const constant half4 *xr = dn_rot + ulong(slot) * 288ul + ulong(ch) * 144ul;
  threadgroup float red[16][32];
  red[sg][lane] = trellis_chunk_576_cb_f32(chunk, r, lane, xr, exp_cb128k);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float acc = params.combine.residual ? float(combine_residual[ulong(rows.first) * p.channels + ulong(col)]) : 0.0f;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      const uint e_s = selected_experts[s];
      const float scale = float(dn_al[ulong(e_s) * 2304ul + ulong(col)]) * kTrellisScale;
      const bfloat exp_bf = bfloat((red[s * 2u][lane] + red[s * 2u + 1u][lane]) * scale);
      acc += routing_weights[s] * float(exp_bf);
    }
    const bfloat own = bfloat(acc);
    const uint packed = rows.first;
    const ulong column = p.state_column + ulong(col);
    tape[ulong(packed) * p.state_stride + column] = own;
    device const bfloat *state_in = splash_lane_buffer<const bfloat>(lanes, 0u);
    const auto at = [&](int t) -> bfloat {
      return t >= 0 ? own : state_in[ulong(kStateRows + t) * p.state_stride + column];
    };
    const uint path = tree[packed].ancestors;
    const int depth = int(tree[packed].depth);
    const auto back = [&](int k) { return at(short_convolution_back(path, depth, k)); };
    const float y = short_convolution_y(ShortConvolutionTaps<float>(taps, col), float4(0.0f), own, back(1), back(2),
                                        back(3), p.divisor);
    const ulong i = ulong(packed) * p.channels + ulong(col);
    output[i] = bfloat((p.residual ? conv_residual[i] : 0.0f) + y);
  }
}

// k128 NF4 o_proj (4 sgs x 6 groups = 24 exact) for M=1 decode.
// Grid: (out_cols / 32, rows, 1), TG: (128, 1, 1).
kernel void fv51_nf4_g128_o_k128(const device uint4 *pay [[buffer(0)]],
                                 const device half *sc [[buffer(1)]],
                                 const constant half4 *x [[buffer(2)]],
                                 device bfloat *out [[buffer(3)]],
                                 const device half4 *eora_a [[buffer(4)]],
                                 const device float4 *eora_t [[buffer(5)]],
                                 constant Fv51LinearParams &p [[buffer(6)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row_blk = tg.x, row = tg.y;
  if (row >= p.rows) return;
  const uint sg = tid >> 5, lane = tid & 31u;
  const constant half4 *xr = x + ulong(row) * 768ul;
  float acc = 0.0f;
  for (uint g = sg * 6u; g < sg * 6u + 6u; ++g) {
    const ulong idx_g = ulong(row_blk) * 24ul + ulong(g);
    const half scale = sc[idx_g * 32ul + ulong(lane)];
    const device uint4 *wp = pay + idx_g * 128ul + ulong(lane);
    half4 a0 = half4(0.0h), a1 = half4(0.0h);
    const uint xb = g * 32u;
    for (uint k = 0u; k < 4u; ++k) {
      const uint4 w = wp[k * 32u];
      const uint xk = xb + k * 8u;
      auto do_u32 = [&](uint word, uint off) __attribute__((always_inline)) {
        a0 = fma(half4(kNf4H[word & 15u], kNf4H[(word >> 4) & 15u],
                       kNf4H[(word >> 8) & 15u], kNf4H[(word >> 12) & 15u]), xr[xk + off], a0);
        a1 = fma(half4(kNf4H[(word >> 16) & 15u], kNf4H[(word >> 20) & 15u],
                       kNf4H[(word >> 24) & 15u], kNf4H[(word >> 28) & 15u]), xr[xk + off + 1u], a1);
      };
      do_u32(w.x, 0u); do_u32(w.y, 2u); do_u32(w.z, 4u); do_u32(w.w, 6u);
    }
    const float4 s = float4(a0) + float4(a1);
    acc = fma(s.x + s.y + s.z + s.w, float(scale), acc);
  }
  threadgroup float red[128];
  red[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float total = red[lane] + red[lane + 32u] + red[lane + 64u] + red[lane + 96u];
    const uint col = row_blk * 32u + lane;
    if (col < p.out_cols) {
      if (p.has_eora) {
        const device half4 *ap = eora_a + ulong(row_blk) * 256ul + ulong(lane);
        const device float4 *tp = eora_t + ulong(row) * 8ul;
        float4 ea = float4(0.0f);
        for (uint k = 0u; k < 8u; ++k) ea = fma(float4(ap[k * 32u]), tp[k], ea);
        total += ea.x + ea.y + ea.z + ea.w;
      }
      out[ulong(row) * ulong(p.out_stride) + ulong(p.out_offset + col)] = bfloat(total);
    }
  }
}

// k128 NF5 K/V projection (4 sgs x 9 groups = 36 exact) for M=1 decode.
// Grid: ((do_k ? 32 : 0) + (do_v ? 32 : 0), rows, 1), TG: (128, 1, 1).
kernel void fv51_attn_kv_nf5_k128(const device uchar *k_pay [[buffer(0)]],
                                  const device half *k_sc [[buffer(1)]],
                                  const device uchar *v_pay [[buffer(2)]],
                                  const device half *v_sc [[buffer(3)]],
                                  const constant half4 *x_rot [[buffer(4)]],
                                  device bfloat *keys_out [[buffer(5)]],
                                  device bfloat *values_out [[buffer(6)]],
                                  constant Fv51AttnQkvParams &p [[buffer(7)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  if (row >= p.rows) return;
  const uint blk = tg.x;
  const bool do_k = (p.include_kv & 4u) != 0u;
  const bool is_v = !do_k || (blk >= 32u);
  const uint rb = (do_k && is_v) ? (blk - 32u) : blk;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint slot = is_v ? p.v_bits : p.k_bits;
  const constant half4 *xr = x_rot + ulong(slot * p.rows + row) * 576ul;
  const device uchar *pay = is_v ? v_pay : k_pay;
  const device half *sc = is_v ? v_sc : k_sc;

  float acc = 0.0f;
  for (uint g = sg * 9u; g < sg * 9u + 9u; ++g) {
    const ulong idx_g = ulong(rb) * 36ul + ulong(g);
    const half scale = sc[idx_g * 32ul + ulong(lane)];
    const device uchar *gp = pay + idx_g * 1280ul;
    const uint4 lo0 = reinterpret_cast<const device uint4 *>(gp)[lane];
    const uint4 lo1 = reinterpret_cast<const device uint4 *>(gp + 512u)[lane];
    const uint2 hi = reinterpret_cast<const device uint2 *>(gp + 1024u)[lane];
    const uint lo_words[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
    half4 a0 = half4(0.0h), a1 = half4(0.0h);
    const uint xb = g * 16u;
    for (uint k = 0u; k < 8u; ++k) {
      const uint lw = lo_words[k];
      const uint hw = ((k < 4u) ? hi.x : hi.y) >> ((k & 3u) * 8u);
      a0 = fma(half4(kNf5H[(lw & 15u) | ((hw << 4) & 16u)],
                     kNf5H[((lw >> 4) & 15u) | ((hw << 3) & 16u)],
                     kNf5H[((lw >> 8) & 15u) | ((hw << 2) & 16u)],
                     kNf5H[((lw >> 12) & 15u) | ((hw << 1) & 16u)]), xr[xb + k * 2u], a0);
      a1 = fma(half4(kNf5H[((lw >> 16) & 15u) | (hw & 16u)],
                     kNf5H[((lw >> 20) & 15u) | ((hw >> 1) & 16u)],
                     kNf5H[((lw >> 24) & 15u) | ((hw >> 2) & 16u)],
                     kNf5H[((lw >> 28) & 15u) | ((hw >> 3) & 16u)]), xr[xb + k * 2u + 1u], a1);
    }
    const float4 s = float4(a0) + float4(a1);
    acc = fma(s.x + s.y + s.z + s.w, float(scale), acc);
  }
  threadgroup float red[128];
  red[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float total = red[lane] + red[lane + 32u] + red[lane + 64u] + red[lane + 96u];
    const uint col = rb * 32u + lane;
    if (is_v) values_out[ulong(row) * 1024ul + ulong(col)] = bfloat(total);
    else keys_out[ulong(row) * 1024ul + ulong(col)] = bfloat(total);
  }
}
