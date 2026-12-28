#pragma once

#include "metal/abi/RelativeAttention.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/kv_q4rot.h"
#include "metal/kernels/common/rms_inverse.h"

// Keys are stored clipped, values over their RMS.

inline float relative_attention_clip(float squares, float clip) {
  return min(clip / (sqrt(squares) + SPLASH_RELATIVE_ATTENTION_CLIP_EPSILON), 1.0f);
}

// Lane l holds dimensions l + 32 i; `largest` is the row's magnitude of K and V, for INT8 pages.
struct RelativeAttentionStored {
  static constexpr constant uint HeadDim = SPLASH_RELATIVE_ATTENTION_HEAD_DIM, Blocks = HeadDim / 32;
  // Bytes between a dimension's staged codes, padded so that a simdgroup's rows start in different banks.
  static constexpr constant uint StagedStride = SplashKvPageTokens + 4, StagedBytes = HeadDim * StagedStride;
  bfloat key[Blocks], value[Blocks];
  float2 largest;
};
template <typename CacheElement>
__attribute__((always_inline)) inline RelativeAttentionStored relative_attention_stored(
    device const bfloat *keys, device const bfloat *values, ulong element, uint lane) {
#pragma clang fp reassociate(off)
  constexpr uint Blocks = RelativeAttentionStored::Blocks;
  float key[Blocks], value[Blocks];
  float key_squares = 0.0f, value_squares = 0.0f;
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    key[i] = float(keys[element + 32 * i + lane]);
    value[i] = float(values[element + 32 * i + lane]);
    key_squares += simd_sum(key[i] * key[i]);
    value_squares += simd_sum(value[i] * value[i]);
  }
  const float clip = relative_attention_clip(key_squares, SPLASH_RELATIVE_ATTENTION_QK_CLIP);
  const float inverse = rsqrt(value_squares / RelativeAttentionStored::HeadDim + kRmsEpsilon);
  RelativeAttentionStored stored;
  stored.largest = 0.0f;
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    stored.key[i] = bfloat(key[i] * clip);
    stored.value[i] = bfloat(value[i] * inverse);
    stored.largest = max(stored.largest, abs(float2(float(stored.key[i]), float(stored.value[i]))));
  }
  if constexpr (SplashKvFormat<CacheElement>::TokenScales)
    stored.largest = float2(simd_max(stored.largest.x), simd_max(stored.largest.y));
  return stored;
}

template <class Value>
__attribute__((always_inline)) inline void relative_attention_store_row_q4rot(
    device const bfloat *keys, device const bfloat *values, ulong element, SplashKvPageTensors<SplashKvQ4Rot> slab,
    uint token, uint lane, Value value) {
#pragma clang fp reassociate(off)
  constexpr uint D = RelativeAttentionStored::HeadDim, Blocks = RelativeAttentionStored::Blocks;
  constexpr uint ByteDims = D / 2;
  float key[Blocks], val[Blocks];
  float key_squares = 0.0f, value_squares = 0.0f;
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    key[i] = float(keys[element + 32 * i + lane]);
    val[i] = float(values[element + 32 * i + lane]);
    key_squares += simd_sum(key[i] * key[i]);
    value_squares += simd_sum(val[i] * val[i]);
  }
  const float clip = relative_attention_clip(key_squares, SPLASH_RELATIVE_ATTENTION_QK_CLIP);
  const float inverse = rsqrt(value_squares / D + kRmsEpsilon);
  float k_rot[Blocks], v_rot[Blocks];
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    k_rot[i] = float(bfloat(key[i] * clip));
    v_rot[i] = float(bfloat(val[i] * inverse));
  }
  splash_q4rot_fwht128_strided(k_rot, lane);
  splash_q4rot_fwht128_strided(v_rot, lane);
  float2 largest = 0.0f;
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) largest = max(largest, abs(float2(k_rot[i], v_rot[i])));
  largest = float2(simd_max(largest.x), simd_max(largest.y));
  const half scale_k = half(largest.x == 0.0f ? 0.0f : largest.x / 7.0f);
  const half scale_v = half(largest.y == 0.0f ? 0.0f : largest.y / 7.0f);
#pragma unroll
  for (uint i = 0; i < Blocks; ++i) {
    const int qk = splash_q4rot_quantize(k_rot[i], scale_k);
    const int qv = splash_q4rot_quantize(v_rot[i], scale_v);
    const int qk_hi = simd_shuffle_xor(qk, 1);
    const int qv_hi = simd_shuffle_xor(qv, 1);
    if ((lane & 1u) == 0u) {
      const uint byte_dim = 16u * i + (lane >> 1);
      slab.keys[splash_kv_key_index<ByteDims>(token, byte_dim)] = splash_q4rot_pack(qk, qk_hi);
      *value(byte_dim) = splash_q4rot_pack(qv, qv_hi);
    }
  }
  if (lane == 0u) {
    slab.key_scales[token] = scale_k;
    slab.value_scales[token] = scale_v;
  }
}

// `value(dimension)` is where a value's code goes.
template <typename CacheElement, class Value>
__attribute__((always_inline)) inline void relative_attention_store_row(
    RelativeAttentionStored stored, SplashKvPageTensors<CacheElement> slab, uint token, uint lane, Value value) {
  constexpr uint D = RelativeAttentionStored::HeadDim;
  static_assert(splash_kv_element_per_dimension<CacheElement>(), "relative attention stores one element a dimension");
#pragma unroll
  for (uint i = 0; i < RelativeAttentionStored::Blocks; ++i) {
    const uint dimension = 32 * i + lane;
    device CacheElement *key = slab.keys + splash_kv_key_index<D>(token, dimension);
    if constexpr (SplashKvFormat<CacheElement>::TokenScales) {
      *key = splash_store_code(float(stored.key[i]), stored.largest.x);
      *value(dimension) = splash_store_code(float(stored.value[i]), stored.largest.y);
    } else {
      *key = stored.key[i];
      *value(dimension) = stored.value[i];
    }
  }
  if constexpr (SplashKvFormat<CacheElement>::TokenScales)
    if (lane == 0) {
      slab.key_scales[token] = stored.largest.x == 0.0f ? 0.0f : stored.largest.x / 127.0f;
      slab.value_scales[token] = stored.largest.y == 0.0f ? 0.0f : stored.largest.y / 127.0f;
    }
}
template <uint KvHeads, typename CacheElement>
__attribute__((always_inline)) inline void relative_attention_store_head(device const bfloat *keys,
                                                                         device const bfloat *values, ulong element,
                                                                         SplashKvPage page, SplashKvLayer kv, uint head,
                                                                         uint token, uint lane) {
  constexpr uint D = RelativeAttentionStored::HeadDim;
  const SplashKvPageTensors<CacheElement> slab = SplashKvAddressing<KvHeads, D, CacheElement>(kv, head).page(page);
  if constexpr (is_same_v<CacheElement, SplashKvQ4Rot>) {
    constexpr uint ByteDims = D / 2;
    relative_attention_store_row_q4rot(keys, values, element, slab, token, lane,
                                       [&](uint byte_dim) __attribute__((always_inline)) {
                                         return slab.values + splash_kv_value_index<ByteDims>(token, byte_dim);
                                       });
  } else {
    relative_attention_store_row(
        relative_attention_stored<CacheElement>(keys, values, element, lane), slab, token, lane,
        [&](uint dimension) __attribute__((always_inline)) {
          return slab.values + splash_kv_value_index<D>(token, dimension);
        });
  }
}

// A threadgroup stores 32 rows of a KV head, four a simdgroup; if they fill an INT8 page, value
// codes are staged to be written 16 bytes at a time.
template <uint KvHeads, typename CacheElement>
inline void relative_attention_store_phase(device const bfloat *keys, device const bfloat *values,
                                           device const SplashKvPage *page_table, device const SplashLaneRows *layout,
                                           constant SplashAttentionParams &params, threadgroup int8_t *staged,
                                           uint3 group, uint thread_index, uint lane, uint simd_group) {
  constexpr uint D = RelativeAttentionStored::HeadDim, N = SplashKvPageTokens, RowsPerSimdgroup = N / 8;
  constexpr uint Stride = RelativeAttentionStored::StagedStride;
  static_assert(Stride % 4 == 0 && (D - 1) * Stride + N <= RelativeAttentionStored::StagedBytes,
                "a dimension's staged codes start at a word, and every one lies in the staged bytes");
  static_assert(8 * 32 == 2 * D, "the store's eight simdgroups are two threads a dimension");
  constant SplashAttentionSequence &sequence = params.sequence[group.z];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, group.z);
  const uint head = group.x, base = group.y * N;
  if (head >= KvHeads || !splash_attention_rows_valid(params, sequence) || base >= rows.rows) return;
  const auto element = [&](uint row) __attribute__((always_inline)) {
    return (ulong(rows.first) + row) * (KvHeads * D) + head * D;
  };
  if constexpr (is_same_v<CacheElement, int8_t>)
    if ((sequence.committed_tokens + base) % N == 0 && base + N <= rows.rows) {
      const SplashKvPageTensors<int8_t> slab =
          SplashKvAddressing<KvHeads, D, int8_t>(params.kv, head).page(splash_store_page(page_table, sequence, base));
      for (uint r = 0; r < RowsPerSimdgroup; ++r) {
        const uint token = simd_group * RowsPerSimdgroup + r;
        relative_attention_store_row(
            relative_attention_stored<int8_t>(keys, values, element(base + token), lane), slab, token, lane,
            [&](uint dimension) __attribute__((always_inline)) { return staged + dimension * Stride + token; });
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint dimension = thread_index / 2, half_page = thread_index % 2 * (N / 2);
      threadgroup const uint *codes =
          reinterpret_cast<threadgroup const uint *>(staged + dimension * Stride + half_page);
      device int8_t *column = slab.values + splash_kv_value_index<D>(half_page, dimension);
      *reinterpret_cast<device uint4 *>(column) = uint4(codes[0], codes[1], codes[2], codes[3]);
      return;
    }
  if constexpr (is_same_v<CacheElement, SplashKvQ4Rot>)
    if ((sequence.committed_tokens + base) % N == 0 && base + N <= rows.rows) {
      constexpr uint ByteDims = D / 2;
      threadgroup uchar *staged_u = reinterpret_cast<threadgroup uchar *>(staged);
      const SplashKvPageTensors<SplashKvQ4Rot> slab = SplashKvAddressing<KvHeads, D, SplashKvQ4Rot>(params.kv, head)
                                                          .page(splash_store_page(page_table, sequence, base));
      for (uint r = 0; r < RowsPerSimdgroup; ++r) {
        const uint token = simd_group * RowsPerSimdgroup + r;
        relative_attention_store_row_q4rot(keys, values, element(base + token), slab, token, lane,
                                           [&](uint byte_dim) __attribute__((always_inline)) {
                                             return staged_u + byte_dim * Stride + token;
                                           });
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (thread_index < ByteDims * 2) {
        const uint byte_dim = thread_index / 2, half_page = (thread_index % 2) * (N / 2);
        threadgroup const uint *codes =
            reinterpret_cast<threadgroup const uint *>(staged_u + byte_dim * Stride + half_page);
        device uchar *column = slab.values + splash_kv_value_index<ByteDims>(half_page, byte_dim);
        *reinterpret_cast<device uint4 *>(column) = uint4(codes[0], codes[1], codes[2], codes[3]);
      }
      return;
    }
  for (uint r = 0; r < RowsPerSimdgroup; ++r) {
    const uint row = base + simd_group * RowsPerSimdgroup + r;
    if (row >= rows.rows) break;
    relative_attention_store_head<KvHeads, CacheElement>(keys, values, element(row),
                                                         splash_store_page(page_table, sequence, row), params.kv, head,
                                                         (sequence.committed_tokens + row) % N, lane);
  }
}
