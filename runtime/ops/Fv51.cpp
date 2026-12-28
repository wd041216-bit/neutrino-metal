#include "ops/Fv51.hpp"

#include "metal/abi/Fv51.h"
#include "metal/abi/MessageGate.h"
#include "metal/abi/MoE.h"
#include "ops/ShortConvolution.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kHidden = 2304;
constexpr uint32_t kAttnWidth = 3072;
constexpr uint32_t kIntermediate = 1152;
constexpr uint32_t kRoutesPerToken = 8;
constexpr uint32_t kEoraRank = 32;

bool envFlag(const char *name, bool defaultValue) noexcept {
  const char *env = std::getenv(name);
  if (!env) return defaultValue;
  return std::strcmp(env, "0") != 0;
}

bool useFv51Mpp() noexcept {
  static const bool enabled = envFlag("NEUTRINO_FV51_MPP", true);
  return enabled;
}

bool useFv51Lut4k() noexcept {
  static const bool enabled = envFlag("NEUTRINO_FV51_LUT4K", false);
  return enabled;
}

bool useFv51TgLut() noexcept {
  static const bool enabled = envFlag("NEUTRINO_FV51_TGLUT", false);
  return enabled;
}

bool useFv51R51V2() noexcept {
  static const bool enabled = envFlag("NEUTRINO_FV51_R51_V2", true);
  return enabled;
}

bool useFv51FuseM1() noexcept {
  static const bool enabled = envFlag("NEUTRINO_FV51_FUSE_M1", true);
  return enabled;
}

bool useFv51K128() noexcept {
  static const bool enabled = envFlag("NEUTRINO_FV51_K128", false);
  return enabled;
}

uint32_t envUint(const char *name, uint32_t defaultValue) noexcept {
  const char *env = std::getenv(name);
  if (!env || !*env) return defaultValue;
  char *end = nullptr;
  const unsigned long val = std::strtoul(env, &end, 10);
  return (end && end != env) ? static_cast<uint32_t>(val) : defaultValue;
}

uint32_t fv51AttnMppMinRows() noexcept {
  static const uint32_t v = envUint("NEUTRINO_FV51_ATTN_MPP_MINR", 17u);
  return v;
}

// 0=legacy(1r+2r), 4=any(single-wave LPT 4r->2r->1r, default)
uint32_t fv51MoeV8Mode() noexcept {
  static const uint32_t mode = []() noexcept -> uint32_t {
    const char *env = std::getenv("NEUTRINO_FV51_MOE_V8_MODE");
    if (env && std::strcmp(env, "legacy") == 0) return 0u;
    if (env && std::strcmp(env, "any") == 0) return 4u;
    return 4u;
  }();
  return mode;
}

bool useFv51Mpp128() noexcept {
  static const bool enabled = envFlag("NEUTRINO_FV51_MPP128", true);
  return enabled;
}

bool useFv51Pf8() noexcept {
  static const bool enabled = envFlag("NEUTRINO_FV51_PF8", false);
  return enabled;
}

uint32_t fv51DnFuse() noexcept {
  static const uint32_t mode = []() noexcept -> uint32_t {
    const char *env = std::getenv("NEUTRINO_FV51_DN_FUSE");
    if (env && std::strcmp(env, "256") == 0) return 256u;
    if (env && std::strcmp(env, "512") == 0) return 512u;
    return 0u;
  }();
  return mode;
}

bool useFv51LmheadM8() noexcept {
  static const bool enabled = envFlag("NEUTRINO_FV51_LMHEAD_M8", true);
  return enabled;
}

bool useFv51LmheadT2M8() noexcept {
  static const bool enabled = envFlag("NEUTRINO_FV51_LMHEAD_T2_M8", true);
  return enabled;
}

bool useFv51LmheadT3M8() noexcept {
  static const bool enabled = envFlag("NEUTRINO_FV51_LMHEAD_T3_M8", true);
  return enabled;
}

uint32_t fv51MsgWide() noexcept {
  static const uint32_t mode = []() noexcept -> uint32_t {
    const char *env = std::getenv("NEUTRINO_FV51_MSG_WIDE");
    if (env && std::strcmp(env, "1") == 0) return 1u;
    if (env && std::strcmp(env, "2") == 0) return 2u;
    return 0u;
  }();
  return mode;
}

bool useFv51MoeDirect() noexcept {
  static const bool enabled = envFlag("NEUTRINO_FV51_MOE_DIRECT", true);
  return enabled;
}

uint32_t fv51MppMaxM() noexcept {
  static const uint32_t maxM = []() noexcept -> uint32_t {
    const char *env = std::getenv("NEUTRINO_FV51_MPP_MAXM");
    if (env && std::strcmp(env, "64") == 0) return 64u;
    if (env && std::strcmp(env, "128") == 0) return 128u;
    return 32u;
  }();
  return maxM;
}

void addR51Rotate2304(metal::CommandGraph &graph, const metal::MetalBuffer &x, const metal::MetalBuffer &sg,
                      const metal::MetalBuffer &q9, const metal::MetalBuffer &xRot, uint32_t rows) {
  const Fv51R51Params params{.rows = rows, .width = kHidden, .has_eora = 0u, .full_stride = 0u};
  graph.add("fv51_r51_rotate_2304", {x, sg, q9, xRot}, params, {9u, rows, 1}, {256, 1, 1});
}

void addR51Rotate3072(metal::CommandGraph &graph, const metal::MetalBuffer &x, const metal::MetalBuffer &sg,
                      const metal::MetalBuffer &q3, const metal::MetalBuffer &xRot, const metal::MetalBuffer &eoraB,
                      const metal::MetalBuffer &eoraT, bool hasEora, uint32_t rows) {
  const Fv51R51Params params{.rows = rows, .width = kAttnWidth, .has_eora = hasEora ? 1u : 0u, .full_stride = 0};
  const metal::MetalBuffer &bBuf = hasEora ? eoraB : eoraT;
  if (rows >= 32u && useFv51R51V2()) {
    graph.add("fv51_r51_3072_v2", {x, sg, q3, xRot, bBuf, eoraT}, params, {3u + (hasEora ? 32u : 0u), rows, 1},
              {128, 1, 1});
    return;
  }
  graph.add("fv51_r51_3072_fused", {x, sg, q3, xRot, bBuf, eoraT}, params, {24u + (hasEora ? 32u : 0u), rows, 1},
            {128, 1, 1});
}

} // namespace

uint64_t Fv51Scratch::requiredBytes(uint32_t maxRows) noexcept {
  if (!maxRows) return 0;
  const uint64_t r = maxRows;
  const auto pageAlign = [](uint64_t bytes) noexcept { return (bytes + 16383ull) & ~16383ull; };
  return pageAlign(r * 3u * kAttnWidth * sizeof(uint16_t)) +
         pageAlign((r * kRoutesPerToken + 128ull) * kHidden * sizeof(uint16_t)) +
         pageAlign(r * kEoraRank * sizeof(float)) +
         pageAlign(r * kRoutesPerToken * kHidden * sizeof(float)) +
         pageAlign((r * kRoutesPerToken + 128ull) * kIntermediate * sizeof(uint16_t)) +
         pageAlign((4ull + r * kRoutesPerToken * 4ull) * 4ull * sizeof(uint32_t)) +
         pageAlign(r * kRoutesPerToken * sizeof(uint32_t)) +
         pageAlign(16ull);
}

Fv51Scratch Fv51Scratch::allocate(metal::MetalBackend &backend, uint32_t maxRows) {
  if (!maxRows) throw std::invalid_argument("Fv51Scratch requires at least one row");
  Fv51Scratch s;
  s.maxRows = maxRows;
  const uint64_t r = maxRows;
  s.xRot = backend.allocateBuffer(r * 3u * kAttnWidth * sizeof(uint16_t), metal::BufferStorage::Private, "fv51.x_rot");
  s.sortedXRot = backend.allocateBuffer((r * kRoutesPerToken + 128ull) * kHidden * sizeof(uint16_t),
                                        metal::BufferStorage::Private, "fv51.sorted_x_rot");
  s.eoraT = backend.allocateBuffer(r * kEoraRank * sizeof(float), metal::BufferStorage::Private, "fv51.eora_t");
  s.moeGu = backend.allocateBuffer(r * kRoutesPerToken * kHidden * sizeof(float), metal::BufferStorage::Private,
                                   "fv51.moe_gu");
  s.moeDnRot = backend.allocateBuffer((r * kRoutesPerToken + 128ull) * kIntermediate * sizeof(uint16_t),
                                      metal::BufferStorage::Private, "fv51.moe_dn_rot");
  s.moeTiles = backend.allocateBuffer((4ull + r * kRoutesPerToken * 4ull) * 4ull * sizeof(uint32_t),
                                      metal::BufferStorage::Private, "fv51.moe_tiles");
  s.moeSortedRoutes = backend.allocateBuffer(r * kRoutesPerToken * sizeof(uint32_t),
                                             metal::BufferStorage::Private, "fv51.moe_sorted_routes");
  s.routerCounter = backend.allocateBuffer(16ull, metal::BufferStorage::Shared, "fv51.router_counter");
  std::memset(s.routerCounter.contents(), 0, 16);
  return s;
}

Fv51Scratch Fv51Scratch::allocateHeadOnly(metal::MetalBackend &backend, uint32_t maxRows) {
  if (!maxRows) throw std::invalid_argument("Fv51Scratch requires at least one row");
  Fv51Scratch s;
  s.maxRows = maxRows;
  s.xRot = backend.allocateBuffer(uint64_t{maxRows} * kHidden * sizeof(uint16_t), metal::BufferStorage::Private,
                                  "fv51.head_x_rot");
  return s;
}

uint64_t Fv51Scratch::allocatedBytes() const noexcept {
  return (xRot ? xRot.allocatedBytes() : 0) + (sortedXRot ? sortedXRot.allocatedBytes() : 0) +
         (eoraT ? eoraT.allocatedBytes() : 0) + (moeGu ? moeGu.allocatedBytes() : 0) +
         (moeDnRot ? moeDnRot.allocatedBytes() : 0) + (moeTiles ? moeTiles.allocatedBytes() : 0) +
         (moeSortedRoutes ? moeSortedRoutes.allocatedBytes() : 0) +
         (routerCounter ? routerCounter.allocatedBytes() : 0);
}

std::vector<metal::MetalBuffer> Fv51Scratch::buffers() const {
  if (!maxRows) return {};
  std::vector<metal::MetalBuffer> out;
  for (const metal::MetalBuffer &buf :
       {xRot, sortedXRot, eoraT, moeGu, moeDnRot, moeTiles, moeSortedRoutes, routerCounter}) {
    if (buf) out.push_back(buf);
  }
  return out;
}

void Fv51::addEmbedding(metal::CommandGraph &graph, const Fv51InklingWeights &weights, metal::MetalBuffer tokens,
                        metal::MetalBuffer outHidden, uint32_t rows) {
  if (!rows) return;
  const Fv51EmbedWeights &e = weights.embed;
  const Fv51EmbedParams params{.rows = rows, .vocab_size = e.vocabSize, .tail_r = e.tailR, ._pad = 0};
  graph.add("fv51_embed",
            {e.tierOfTok, e.rowOfTok, e.q4Q, e.q4Sc, e.q3Q, e.q3Sc, e.tailP, e.tailAl, e.t0W, e.sg, e.q9,
             weights.vocabLutI8, std::move(tokens), std::move(outHidden)},
            params, {rows, 1, 1}, {256, 1, 1});
}

void Fv51::addAttentionQkv(metal::CommandGraph &graph, const Fv51LayerWeights &layer,
                           const std::array<metal::MetalBuffer, 3> &inputs, metal::MetalBuffer fullPacked,
                           uint32_t fullPackedStride, metal::MetalBuffer keys, metal::MetalBuffer values,
                           const QuantizedSegment &sinkSegment, uint32_t rows, const Fv51Scratch &scratch) {
  if (!rows) return;
  if (rows > scratch.maxRows) throw std::invalid_argument("Fv51 attention rows exceed scratch");

  const bool hasEora = static_cast<bool>(layer.qEoraA && layer.qEoraB);
  const bool kDiff = !inputs[1].sameView(inputs[0]);
  const bool vDiff0 = !inputs[2].sameView(inputs[0]);
  const bool vDiff1 = !inputs[2].sameView(inputs[1]);
  const uint32_t kSlot = kDiff ? 1u : 0u;
  const uint32_t vSlot = !vDiff0 ? 0u : (!vDiff1 ? kSlot : 2u);
  const uint32_t rotMask = (kSlot == 1u ? 1u : 0u) | (vSlot == 2u ? 2u : 0u);
  const uint32_t rotTgs = 9u + ((rotMask & 1u) ? 9u : 0u) + ((rotMask & 2u) ? 9u : 0u);

  // 1. Batched dispatch: rotate distinct Q/K/V inputs, optional EoRA-B, and 24-row sink.
  const Fv51R51Params rp{
      .rows = rows, .width = rotMask, .has_eora = hasEora ? 1u : 0u, .full_stride = fullPackedStride};
  const metal::MetalBuffer &qEoraBBuf = hasEora ? layer.qEoraB : scratch.eoraT;
  if (rows >= 32u && useFv51R51V2()) {
    const uint32_t numSlots = 1u + ((rotMask & 1u) ? 1u : 0u) + ((rotMask & 2u) ? 1u : 0u);
    graph.add("fv51_r51_qkv_2304_v2",
              {inputs[0], inputs[1], inputs[2], layer.sgAttnIn, layer.qAttnIn, scratch.xRot, qEoraBBuf, scratch.eoraT,
               sinkSegment.plane0, fullPacked},
              rp, {numSlots + (hasEora ? 32u : 0u) + 24u, rows, 1}, {256, 1, 1});
  } else {
    graph.add("fv51_r51_qkv_2304",
              {inputs[0], inputs[1], inputs[2], layer.sgAttnIn, layer.qAttnIn, scratch.xRot, qEoraBBuf, scratch.eoraT,
               sinkSegment.plane0, fullPacked},
              rp, {rotTgs + (hasEora ? 32u : 0u) + 24u, rows, 1}, {256, 1, 1});
  }

  // 2. Single pure-NF4 dispatch for Q + OG + REL + optional Q-EoRA-A (+ K/V whenever NF4).
  const bool kNf4 = layer.kBits == 4;
  const bool vNf4 = layer.vBits == 4;
  const uint32_t nf4Tgs = 204u + (kNf4 ? 32u : 0u) + (vNf4 ? 32u : 0u);
  const Fv51AttnQkvParams qp{.rows = rows,
                             .full_stride = fullPackedStride,
                             .has_eora = hasEora ? 1u : 0u,
                             .include_kv = (kNf4 ? 1u : 0u) | (vNf4 ? 2u : 0u) | (!kNf4 ? 4u : 0u) |
                                           (!vNf4 ? 8u : 0u),
                             .k_bits = kSlot,
                             .v_bits = vSlot};
  const metal::MetalBuffer &qEoraABuf = hasEora ? layer.qEoraA : scratch.eoraT;
  const bool useMpp = rows >= fv51AttnMppMinRows() && useFv51Mpp();
  const bool useMpp128 = useMpp && rows >= 512u && useFv51Mpp128();
  if (useMpp128) {
    const uint32_t rowTiles = (rows + 127u) / 128u;
    graph.add("fv51_attn_qkv_nf4_mpp128",
              {layer.qPay, layer.qSc, layer.ogPay, layer.ogSc, layer.relPay, layer.relSc, layer.kPay, layer.kSc,
               layer.vPay, layer.vSc, qEoraABuf, scratch.eoraT, scratch.xRot, fullPacked, keys, values},
              qp, {nf4Tgs / 2u, rowTiles, 1}, {128, 1, 1});
  } else if (useMpp) {
    const uint32_t rowTiles = (rows + 31u) / 32u;
    graph.add("fv51_attn_qkv_nf4_mpp",
              {layer.qPay, layer.qSc, layer.ogPay, layer.ogSc, layer.relPay, layer.relSc, layer.kPay, layer.kSc,
               layer.vPay, layer.vSc, qEoraABuf, scratch.eoraT, scratch.xRot, fullPacked, keys, values},
              qp, {nf4Tgs / 4u, rowTiles, 1}, {128, 1, 1});
  } else {
    const uint32_t rowBatches = (rows + 3u) / 4u;
    graph.add(rows == 1 ? "fv51_attn_qkv_nf4" : "fv51_attn_qkv_nf4_m",
              {layer.qPay, layer.qSc, layer.ogPay, layer.ogSc, layer.relPay, layer.relSc, layer.kPay, layer.kSc,
               layer.vPay, layer.vSc, qEoraABuf, scratch.eoraT, scratch.xRot, fullPacked, keys, values},
              qp, {nf4Tgs, rows == 1 ? 1u : rowBatches, 1}, {96, 1, 1});
  }

  // 3. Optional single pure-NF5 dispatch for K and/or V when 5-bit.
  const uint32_t nf5Tgs = (!kNf4 ? 32u : 0u) + (!vNf4 ? 32u : 0u);
  if (nf5Tgs) {
    if (useMpp128) {
      graph.add("fv51_attn_kv_nf5_mpp128",
                {layer.kPay, layer.kSc, layer.vPay, layer.vSc, scratch.xRot, keys, values}, qp,
                {nf5Tgs / 2u, (rows + 127u) / 128u, 1}, {128, 1, 1});
    } else if (useMpp) {
      graph.add("fv51_attn_kv_nf5_mpp",
                {layer.kPay, layer.kSc, layer.vPay, layer.vSc, scratch.xRot, keys, values}, qp,
                {nf5Tgs / 4u, (rows + 31u) / 32u, 1}, {128, 1, 1});
    } else if (rows == 1u && useFv51K128()) {
      graph.add("fv51_attn_kv_nf5_k128",
                {layer.kPay, layer.kSc, layer.vPay, layer.vSc, scratch.xRot, keys, values}, qp,
                {nf5Tgs, 1u, 1}, {128, 1, 1});
    } else {
      const uint32_t rowBatches = (rows + 3u) / 4u;
      graph.add(rows == 1 ? "fv51_attn_kv_nf5" : "fv51_attn_kv_nf5_m",
                {layer.kPay, layer.kSc, layer.vPay, layer.vSc, scratch.xRot, keys, values}, qp,
                {nf5Tgs, rows == 1 ? 1u : rowBatches, 1}, {192, 1, 1});
    }
  }
}

void Fv51::addAttentionOutput(metal::CommandGraph &graph, const Fv51LayerWeights &layer, metal::MetalBuffer attnHidden,
                              metal::MetalBuffer attnOutput, uint32_t rows, const Fv51Scratch &scratch) {
  if (!rows) return;
  if (rows > scratch.maxRows) throw std::invalid_argument("Fv51 attention output rows exceed scratch");
  const bool hasEora = static_cast<bool>(layer.oEoraA && layer.oEoraB);
  addR51Rotate3072(graph, attnHidden, layer.sgOIn, layer.qOIn, scratch.xRot, layer.oEoraB, scratch.eoraT, hasEora,
                   rows);
  const Fv51LinearParams params{.rows = rows,
                                .out_cols = kHidden,
                                .in_cols = kAttnWidth,
                                .out_stride = kHidden,
                                .out_offset = 0,
                                .has_eora = hasEora ? 1u : 0u};
  const metal::MetalBuffer &aBuf = hasEora ? layer.oEoraA : scratch.eoraT;
  if (rows >= 512u && useFv51Mpp() && useFv51Mpp128()) {
    graph.add("fv51_nf4_g128_o_mpp128",
              {layer.oPay, layer.oSc, scratch.xRot, attnOutput, aBuf, scratch.eoraT}, params,
              {36u, (rows + 127u) / 128u, 1}, {128, 1, 1});
  } else if (rows >= fv51AttnMppMinRows() && useFv51Mpp()) {
    graph.add("fv51_nf4_g128_o_mpp",
              {layer.oPay, layer.oSc, scratch.xRot, attnOutput, aBuf, scratch.eoraT}, params,
              {18u, (rows + 31u) / 32u, 1}, {128, 1, 1});
  } else if (rows == 1u && useFv51K128()) {
    graph.add("fv51_nf4_g128_o_k128",
              {layer.oPay, layer.oSc, scratch.xRot, attnOutput, aBuf, scratch.eoraT}, params,
              {kHidden / 32u, 1u, 1}, {128, 1, 1});
  } else {
    const uint32_t rowBatches = (rows + 3u) / 4u;
    graph.add(rows == 1 ? "fv51_nf4_g128_o" : "fv51_nf4_g128_o_m",
              {layer.oPay, layer.oSc, scratch.xRot, attnOutput, aBuf, scratch.eoraT}, params,
              {kHidden / 32u, rows == 1 ? 1u : rowBatches, 1}, {256, 1, 1});
  }
}

void Fv51::addMoeRouting(metal::CommandGraph &graph, const Fv51LayerWeights &layer, const MoeBuffers &buffers,
                         const BlockMoeWeights &moeWeights, uint32_t rows, const Fv51Scratch &scratch) {
  if (!rows) return;
  if (rows > scratch.maxRows) throw std::invalid_argument("Fv51 MoE routing rows exceed scratch");
  const Fv51R51Params rp{.rows = rows, .width = kHidden, .has_eora = 0, .full_stride = 0};
  if (rows == 1u && useFv51FuseM1() && scratch.routerCounter) {
    graph.add("fv51_moe_r51_router_topk_m1",
              {buffers.input, layer.sgGu, layer.qGu, scratch.xRot, moeWeights.router.plane0,
               buffers.scratch.groupedInput, moeWeights.selectionBias, buffers.scratch.selectedExperts,
               buffers.scratch.routingWeights, buffers.scratch.routeRows, scratch.routerCounter},
              rp, {25, 1, 1}, {256, 1, 1});
    return;
  }
  if (rows >= 32u && useFv51R51V2()) {
    graph.add("fv51_moe_r51_and_router_v2",
              {buffers.input, layer.sgGu, layer.qGu, scratch.xRot, moeWeights.router.plane0,
               buffers.scratch.groupedInput},
              rp, {17, rows, 1}, {256, 1, 1});
  } else {
    graph.add("fv51_moe_r51_and_router",
              {buffers.input, layer.sgGu, layer.qGu, scratch.xRot, moeWeights.router.plane0,
               buffers.scratch.groupedInput},
              rp, {25, rows, 1}, {256, 1, 1});
  }
  const Fv51MoeParams tp{.rows = rows, .routes_per_row = kRoutesPerToken, .out_cols = kHidden, .in_cols = kHidden};
  const uint32_t v8Mode = (rows > 1u && rows <= 16u && !useFv51Lut4k()) ? fv51MoeV8Mode() : 0u;
  if (v8Mode == 4u) {
    graph.add("fv51_moe_topk_group_v8_any",
              {buffers.scratch.groupedInput, moeWeights.selectionBias, buffers.scratch.selectedExperts,
               buffers.scratch.routingWeights, buffers.scratch.routeRows, scratch.moeTiles, scratch.moeSortedRoutes},
              tp, {1, 1, 1}, {128, 1, 1});
    return;
  }
  graph.add("fv51_moe_topk_route",
            {buffers.scratch.groupedInput, moeWeights.selectionBias, buffers.scratch.selectedExperts,
             buffers.scratch.routingWeights, buffers.scratch.routeRows},
            tp, {rows, 1, 1}, {128, 1, 1});
  if (rows > 1) {
    const bool moeUseMpp = rows >= 17u && useFv51Mpp();
    if (moeUseMpp && useFv51MoeDirect() && !useFv51Lut4k() && scratch.sortedXRot) {
      const uint32_t maxM = (rows <= 16u) ? 32u : fv51MppMaxM();
      const char *gtName = (maxM == 32u) ? "fv51_moe_group_tiles_v4_m32"
                         : (maxM == 64u) ? "fv51_moe_group_tiles_v4_m64"
                                         : "fv51_moe_group_tiles_v4_m128";
      graph.add(gtName,
                {buffers.scratch.selectedExperts, scratch.moeTiles, scratch.moeSortedRoutes}, tp, {1, 1, 1},
                {128, 1, 1});
    } else if (moeUseMpp) {
      graph.add("fv51_moe_group_tiles_v2",
                {buffers.scratch.selectedExperts, scratch.moeTiles, scratch.moeSortedRoutes}, tp, {1, 1, 1},
                {128, 1, 1});
    } else {
      graph.add("fv51_moe_group_tiles", {buffers.scratch.selectedExperts, scratch.moeTiles}, tp, {1, 1, 1}, {128, 1, 1});
    }
  }
}

void Fv51::addMoeExperts(metal::CommandGraph &graph, const Fv51InklingWeights &weights, const Fv51LayerWeights &layer,
                         const MoeBuffers &buffers, uint32_t rows, const Fv51Scratch &scratch) {
  if (!rows) return;
  if (rows > scratch.maxRows) throw std::invalid_argument("Fv51 MoE rows exceed scratch");
  const uint32_t totalRoutes = rows * kRoutesPerToken;
  const uint32_t v8Mode = (rows > 1u && rows <= 16u && !useFv51Lut4k()) ? fv51MoeV8Mode() : 0u;
  const bool useV8Any = (v8Mode == 4u);
  const bool useMpp = rows >= 17u && useFv51Mpp();
  const bool useLut = useFv51Lut4k() && static_cast<bool>(weights.expLutI8);
  const bool useTgLut = useLut && useFv51TgLut();
  const bool useDirect = useMpp && !useLut && useFv51MoeDirect() && static_cast<bool>(scratch.sortedXRot);
  const uint32_t maxM = (rows <= 16u) ? 32u : fv51MppMaxM();
  const metal::MetalBuffer &cbOrLut = useLut ? weights.expLutI8 : weights.expCb128k;

  const Fv51MoeParams guParams{.rows = rows, .routes_per_row = kRoutesPerToken, .out_cols = kHidden, .in_cols = kHidden};
  if (rows == 1) {
    const char *guName = useLut ? "fv51_moe_gu_lut4k"
                       : (useFv51Pf8() ? "fv51_moe_gu_pf8" : "fv51_moe_gu");
    graph.add(guName,
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, buffers.scratch.selectedExperts, scratch.xRot,
               cbOrLut, scratch.moeGu},
              guParams, {kHidden / 32u, totalRoutes, 1}, {128, 1, 1});
  } else if (useV8Any) {
    const metal::IndirectGrid gridAny{scratch.moeTiles, 0};
    graph.add("fv51_moe_gu_any",
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes, scratch.xRot,
               weights.expCb128k, scratch.moeGu},
              guParams, {kHidden / 32u, totalRoutes, 1}, gridAny, {128, 1, 1});
  } else if (useDirect) {
    graph.add("fv51_moe_gather_sorted_x",
              {scratch.moeSortedRoutes, scratch.xRot, scratch.sortedXRot, scratch.moeDnRot},
              guParams, {totalRoutes + 128u, 1, 1}, {128, 1, 1});
    const metal::IndirectGrid grid1{scratch.moeTiles, 0};
    const metal::IndirectGrid grid2{scratch.moeTiles, 16};
    const metal::IndirectGrid grid32{scratch.moeTiles, 32};
    const metal::IndirectGrid gridBig{scratch.moeTiles, 48};
    graph.add("fv51_moe_gu_1r_v4",
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.sortedXRot, cbOrLut,
               scratch.moeGu},
              guParams, {kHidden / 32u, totalRoutes, 1}, grid1, {128, 1, 1});
    graph.add("fv51_moe_gu_2r_v4",
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.sortedXRot, cbOrLut,
               scratch.moeGu},
              guParams, {kHidden / 32u, std::max(1u, totalRoutes / 2u), 1}, grid2, {128, 1, 1});
    graph.add("fv51_moe_gu_mpp32_direct",
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.sortedXRot, cbOrLut,
               scratch.moeGu},
              guParams, {18u, std::max(1u, totalRoutes / 4u), 1}, grid32, {128, 1, 1});
    if (maxM >= 64u) {
      graph.add(maxM == 64u ? "fv51_moe_gu_mpp64_direct" : "fv51_moe_gu_mpp128_direct",
                {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.sortedXRot, cbOrLut,
                 scratch.moeGu},
                guParams, {36u, std::max(1u, (totalRoutes + 32u) / 33u), 1}, gridBig, {128, 1, 1});
    }
  } else if (useMpp) {
    const metal::IndirectGrid grid1{scratch.moeTiles, 0};
    const metal::IndirectGrid grid2{scratch.moeTiles, 16};
    const metal::IndirectGrid gridMpp{scratch.moeTiles, 32};
    graph.add(useLut ? "fv51_moe_gu_1r_lut4k_v2" : "fv51_moe_gu_1r_v2",
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.xRot, cbOrLut,
               scratch.moeGu},
              guParams, {kHidden / 32u, totalRoutes, 1}, grid1, {128, 1, 1});
    graph.add(useLut ? "fv51_moe_gu_2r_lut4k_v2" : "fv51_moe_gu_2r_v2",
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.xRot, cbOrLut,
               scratch.moeGu},
              guParams, {kHidden / 32u, std::max(1u, totalRoutes / 2u), 1}, grid2, {128, 1, 1});
    graph.add(useLut ? (useTgLut ? "fv51_moe_gu_mpp_tglut" : "fv51_moe_gu_mpp_lut4k") : "fv51_moe_gu_mpp",
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes, scratch.xRot,
               cbOrLut, scratch.moeGu},
              guParams, {18u, std::max(1u, totalRoutes / 4u), 1}, gridMpp, {128, 1, 1});
  } else {
    const metal::IndirectGrid grid1{scratch.moeTiles, 0};
    const metal::IndirectGrid grid2{scratch.moeTiles, 16};
    const char *gu1 = useLut ? "fv51_moe_gu_1r_lut4k_v1" : "fv51_moe_gu_1r";
    const char *gu2 = useLut ? "fv51_moe_gu_2r_lut4k_v1" : "fv51_moe_gu_2r";
    graph.add(gu1,
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.xRot, cbOrLut,
               scratch.moeGu},
              guParams, {kHidden / 32u, totalRoutes, 1}, grid1, {128, 1, 1});
    graph.add(gu2,
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.xRot, cbOrLut,
               scratch.moeGu},
              guParams, {kHidden / 32u, totalRoutes / 2u, 1}, grid2, {128, 1, 1});
  }

  if (totalRoutes >= 32u && useFv51R51V2()) {
    graph.add("fv51_moe_swiglu_r51_v2", {scratch.moeGu, layer.sgDn, layer.qDn, scratch.moeDnRot}, guParams,
              {totalRoutes, 1, 1}, {128, 1, 1});
  } else {
    graph.add("fv51_moe_swiglu_r51", {scratch.moeGu, layer.sgDn, layer.qDn, scratch.moeDnRot}, guParams,
              {9, totalRoutes, 1}, {128, 1, 1});
  }

  const Fv51MoeParams dnParams{
      .rows = rows, .routes_per_row = kRoutesPerToken, .out_cols = kHidden, .in_cols = kIntermediate};
  if (rows == 1) {
    const char *dnName = useLut ? "fv51_moe_dn_lut4k"
                       : (useFv51Pf8() ? "fv51_moe_dn_pf8" : "fv51_moe_dn");
    graph.add(dnName,
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, buffers.scratch.selectedExperts, buffers.scratch.routeRows,
               scratch.moeDnRot, cbOrLut, buffers.scratch.expertOutput},
              dnParams, {kHidden / 32u, totalRoutes, 1}, {64, 1, 1});
  } else if (useV8Any) {
    const metal::IndirectGrid gridAny{scratch.moeTiles, 0};
    graph.add("fv51_moe_dn_any",
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes,
               buffers.scratch.routeRows, scratch.moeDnRot, weights.expCb128k, buffers.scratch.expertOutput},
              dnParams, {kHidden / 32u, totalRoutes, 1}, gridAny, {64, 1, 1});
  } else if (useDirect) {
    const metal::IndirectGrid grid1{scratch.moeTiles, 0};
    const metal::IndirectGrid grid2{scratch.moeTiles, 16};
    const metal::IndirectGrid grid32{scratch.moeTiles, 32};
    const metal::IndirectGrid gridBig{scratch.moeTiles, 48};
    graph.add("fv51_moe_dn_1r_v4",
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes,
               buffers.scratch.routeRows, scratch.moeDnRot, cbOrLut, buffers.scratch.expertOutput},
              dnParams, {kHidden / 32u, totalRoutes, 1}, grid1, {64, 1, 1});
    graph.add("fv51_moe_dn_2r_v4",
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes,
               buffers.scratch.routeRows, scratch.moeDnRot, cbOrLut, buffers.scratch.expertOutput},
              dnParams, {kHidden / 32u, std::max(1u, totalRoutes / 2u), 1}, grid2, {64, 1, 1});
    graph.add("fv51_moe_dn_mpp32_direct",
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes,
               buffers.scratch.routeRows, scratch.moeDnRot, cbOrLut, buffers.scratch.expertOutput},
              dnParams, {18u, std::max(1u, totalRoutes / 4u), 1}, grid32, {128, 1, 1});
    if (maxM >= 64u) {
      graph.add(maxM == 64u ? "fv51_moe_dn_mpp64_direct" : "fv51_moe_dn_mpp128_direct",
                {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes,
                 buffers.scratch.routeRows, scratch.moeDnRot, cbOrLut, buffers.scratch.expertOutput},
                dnParams, {36u, std::max(1u, (totalRoutes + 32u) / 33u), 1}, gridBig, {128, 1, 1});
    }
  } else if (useMpp) {
    const metal::IndirectGrid grid1{scratch.moeTiles, 0};
    const metal::IndirectGrid grid2{scratch.moeTiles, 16};
    const metal::IndirectGrid gridMpp{scratch.moeTiles, 32};
    graph.add(useLut ? "fv51_moe_dn_1r_lut4k_v2" : "fv51_moe_dn_1r_v2",
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, buffers.scratch.routeRows,
               scratch.moeDnRot, cbOrLut, buffers.scratch.expertOutput},
              dnParams, {kHidden / 32u, totalRoutes, 1}, grid1, {64, 1, 1});
    graph.add(useLut ? "fv51_moe_dn_2r_lut4k_v2" : "fv51_moe_dn_2r_v2",
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, buffers.scratch.routeRows,
               scratch.moeDnRot, cbOrLut, buffers.scratch.expertOutput},
              dnParams, {kHidden / 32u, std::max(1u, totalRoutes / 2u), 1}, grid2, {64, 1, 1});
    graph.add(useLut ? (useTgLut ? "fv51_moe_dn_mpp_tglut" : "fv51_moe_dn_mpp_lut4k") : "fv51_moe_dn_mpp",
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes,
               buffers.scratch.routeRows, scratch.moeDnRot, cbOrLut, buffers.scratch.expertOutput},
              dnParams, {18u, std::max(1u, totalRoutes / 4u), 1}, gridMpp, {128, 1, 1});
  } else {
    const metal::IndirectGrid grid1{scratch.moeTiles, 0};
    const metal::IndirectGrid grid2{scratch.moeTiles, 16};
    const char *dn1 = useLut ? "fv51_moe_dn_1r_lut4k_v1" : "fv51_moe_dn_1r";
    const char *dn2 = useLut ? "fv51_moe_dn_2r_lut4k_v1" : "fv51_moe_dn_2r";
    graph.add(dn1,
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, buffers.scratch.routeRows,
               scratch.moeDnRot, cbOrLut, buffers.scratch.expertOutput},
              dnParams, {kHidden / 32u, totalRoutes, 1}, grid1, {64, 1, 1});
    graph.add(dn2,
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, buffers.scratch.routeRows,
               scratch.moeDnRot, cbOrLut, buffers.scratch.expertOutput},
              dnParams, {kHidden / 32u, totalRoutes / 2u, 1}, grid2, {64, 1, 1});
  }
}

bool Fv51::addMoeExpertsAndCombineConvM1(metal::CommandGraph &graph, const Fv51InklingWeights &weights,
                                         const Fv51LayerWeights &layer, const MoeBuffers &buffers,
                                         const BlockMoeWeights &, const ShortConvVerify &c,
                                         const Fv51Scratch &scratch) {
  const uint32_t dnFuse = fv51DnFuse();
  const bool useLut = useFv51FuseM1() && useFv51Lut4k() && static_cast<bool>(weights.expLutI8);
  const bool useCbFuse = (dnFuse == 256u || dnFuse == 512u) && static_cast<bool>(weights.expCb128k);
  if (!useLut && !useCbFuse) return false;
  if (c.rows.rows != 1u || c.rows.sequences != 1u || c.shape.channels != kHidden) return false;
  const uint32_t totalRoutes = kRoutesPerToken;
  const Fv51MoeParams guParams{.rows = 1u, .routes_per_row = kRoutesPerToken, .out_cols = kHidden, .in_cols = kHidden};
  const metal::MetalBuffer &cbOrLut = useCbFuse ? weights.expCb128k : weights.expLutI8;
  graph.add(useCbFuse ? (useFv51Pf8() ? "fv51_moe_gu_pf8" : "fv51_moe_gu") : "fv51_moe_gu_lut4k",
            {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, buffers.scratch.selectedExperts, scratch.xRot,
             cbOrLut, scratch.moeGu},
            guParams, {kHidden / 32u, totalRoutes, 1}, {128, 1, 1});
  graph.add("fv51_moe_swiglu_r51", {scratch.moeGu, layer.sgDn, layer.qDn, scratch.moeDnRot}, guParams,
            {9, totalRoutes, 1}, {128, 1, 1});
  const MoeCombineParams combineParams{.rows = 1u,
                                       .hidden_size = kHidden,
                                       .routes_per_row = kRoutesPerToken,
                                       .residual = static_cast<bool>(buffers.residual) ? 1u : 0u};
  const ShortConvolutionParams convParams =
      ShortConvolution::verifyParams(c.buffers, c.shape, c.matrices, c.state, c.layout, c.rows, c.tree, c.tape);
  const metal::MetalBuffer &combRes = buffers.residual ? buffers.residual : buffers.input;
  const metal::MetalBuffer &convRes = c.buffers.residual ? c.buffers.residual : c.buffers.output;
  const char *dnKernel = useCbFuse ? (dnFuse == 512u ? "fv51_moe_dn_combine_conv_m1_cb512"
                                                     : "fv51_moe_dn_combine_conv_m1_cb256")
                                   : "fv51_moe_dn_combine_conv_m1";
  const uint32_t dnThreads = (useCbFuse && dnFuse == 512u) ? 512u : 256u;
  graph.add(dnKernel,
            {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, buffers.scratch.selectedExperts,
             buffers.scratch.routingWeights, scratch.moeDnRot, cbOrLut, combRes,
             c.buffers.taps, convRes, c.buffers.output, c.layout, c.tree, c.tape},
            MoeCombineConvolutionParams{combineParams, convParams}, {kHidden / 32u, 1, 1}, {dnThreads, 1, 1});
  graph.addresses(c.matrices);
  return true;
}

void Fv51::addMessageGates(metal::CommandGraph &graph, const MessageGateBuffers &buffers,
                           std::span<const MessageGateInput> gates, uint32_t hidden) {
  const auto count = static_cast<uint32_t>(gates.size());
  const uint32_t wide = fv51MsgWide();
  MessageGateParams p{.rows = 1,
                      .hidden = hidden,
                      .gates = count,
                      .x_stride = buffers.inputs * hidden,
                      .state_plane = buffers.planeRows * hidden,
                      .splits = 1,
                      .slices = (wide >= 1u) ? 24u : 18u,
                      .inputs = {},
                      .messages = {}};
  for (uint32_t i = 0; i < count; ++i) {
    p.inputs[i] = gates[i].input;
    p.messages[i] = gates[i].message;
  }
  const auto slot = [&](uint32_t i) -> const MessageGateInput & { return gates[i < count ? i : 0]; };
  if (wide == 2u) {
    graph.add("fv51_msg_gate_down_w64",
              {buffers.x, buffers.states, buffers.rows, slot(0).weights.down.plane0, slot(1).weights.down.plane0,
               slot(2).weights.down.plane0, buffers.sums},
              p, {count * 64u, 1, 1}, {32, 1, 1});
  } else if (wide == 1u) {
    graph.add("fv51_msg_gate_down_w32",
              {buffers.x, buffers.states, buffers.rows, slot(0).weights.down.plane0, slot(1).weights.down.plane0,
               slot(2).weights.down.plane0, buffers.sums},
              p, {count * 32u, 1, 1}, {64, 1, 1});
  } else {
    graph.add("fv51_msg_gate_down",
              {buffers.x, buffers.states, buffers.rows, slot(0).weights.down.plane0, slot(1).weights.down.plane0,
               slot(2).weights.down.plane0, buffers.sums},
              p, {count * 16u, 1, 1}, {128, 1, 1});
  }
  if (wide >= 1u) {
    graph.add("fv51_msg_gate_apply_w24",
              {buffers.x, buffers.states, buffers.rows, buffers.sums, slot(0).weights.forget.plane0,
               slot(1).weights.forget.plane0, slot(2).weights.forget.plane0, slot(0).weights.gain.plane0,
               slot(1).weights.gain.plane0, slot(2).weights.gain.plane0, slot(0).norm.buffer, slot(1).norm.buffer,
               slot(2).norm.buffer, slot(0).output, slot(1).output, slot(2).output, buffers.gated, buffers.squares,
               buffers.counters},
              p, {count * 24u, 1, 1}, {96, 1, 1});
  } else {
    graph.add("fv51_msg_gate_apply",
              {buffers.x, buffers.states, buffers.rows, buffers.sums, slot(0).weights.forget.plane0,
               slot(1).weights.forget.plane0, slot(2).weights.forget.plane0, slot(0).weights.gain.plane0,
               slot(1).weights.gain.plane0, slot(2).weights.gain.plane0, slot(0).norm.buffer, slot(1).norm.buffer,
               slot(2).norm.buffer, slot(0).output, slot(1).output, slot(2).output, buffers.gated, buffers.squares,
               buffers.counters},
              p, {count * 18u, 1, 1}, {128, 1, 1});
  }
}

void Fv51::addHead(metal::CommandGraph &graph, const Fv51InklingWeights &weights, metal::MetalBuffer hidden,
                   metal::MetalBuffer logits, uint32_t vocabStride, uint32_t rows, const Fv51Scratch &scratch,
                   bool includeTail) {
  if (!rows) return;
  if (rows > scratch.maxRows) throw std::invalid_argument("Fv51 head rows exceed scratch");
  const Fv51HeadWeights &h = weights.head;
  const uint32_t vocabTokens = h.n4 + h.n3 + h.nt + h.n0;

  addR51Rotate2304(graph, hidden, h.sg, h.q9, scratch.xRot, rows);

  const Fv51LmHeadParams p0{.rows = rows,
                            .tier_rows = h.n0,
                            .perm_offset = h.n4 + h.n3 + h.nt,
                            .vocab_stride = vocabStride,
                            .vocab_tokens = vocabTokens,
                            ._pad = 0};
  const uint32_t rowBatches = (rows + 3u) / 4u;
  graph.add(rows == 1 ? "fv51_lmhead_t0" : "fv51_lmhead_t0_m", {h.t0W, hidden, h.invPerm, logits}, p0,
            {h.n0, rows == 1 ? 1u : rowBatches, 1}, {256, 1, 1});
  const Fv51LmHeadParams p1{.rows = rows,
                            .tier_rows = h.n4,
                            .perm_offset = 0,
                            .vocab_stride = vocabStride,
                            .vocab_tokens = vocabTokens,
                            ._pad = 0};
  const bool useM8 = rows >= 5u && useFv51LmheadM8();
  const uint32_t rowBatches8 = (rows + 7u) / 8u;
  graph.add(rows == 1 ? "fv51_lmhead_t1_nf4" : (useM8 ? "fv51_lmhead_t1_nf4_m8" : "fv51_lmhead_t1_nf4_m"),
            {h.t1Pay, h.t1Sc, scratch.xRot, h.invPerm, logits}, p1,
            {h.n4 / 32u, rows == 1 ? 1u : (useM8 ? rowBatches8 : rowBatches), 1}, {192, 1, 1});

  const Fv51LmHeadParams p2{.rows = rows,
                            .tier_rows = h.n3,
                            .perm_offset = h.n4,
                            .vocab_stride = vocabStride,
                            .vocab_tokens = vocabTokens,
                            ._pad = 0};
  const bool useT2M8 = rows >= 5u && useFv51LmheadT2M8();
  graph.add(rows == 1 ? "fv51_lmhead_t2_nf3" : (useT2M8 ? "fv51_lmhead_t2_nf3_m8" : "fv51_lmhead_t2_nf3_m"),
            {h.t2Pay, h.t2Sc, scratch.xRot, h.invPerm, logits}, p2,
            {h.n3 / 32u, rows == 1 ? 1u : (useT2M8 ? rowBatches8 : rowBatches), 1}, {192, 1, 1});

  const Fv51LmHeadParams p3{.rows = rows,
                            .tier_rows = h.nt,
                            .perm_offset = h.n4 + h.n3,
                            .vocab_stride = vocabStride,
                            .vocab_tokens = vocabTokens,
                            ._pad = 0};
  if (includeTail) {
    const bool useLut = useFv51Lut4k() && static_cast<bool>(weights.vocabLutI8);
    const bool useT3M8 = !useLut && rows >= 5u && useFv51LmheadT3M8();
    const char *t3Name = rows == 1 ? (useLut ? "fv51_lmhead_t3_trellis_lut4k" : "fv51_lmhead_t3_trellis")
                       : useLut ? "fv51_lmhead_t3_trellis_m_lut4k"
                       : useT3M8 ? "fv51_lmhead_t3_trellis_m8" : "fv51_lmhead_t3_trellis_m";
    graph.add(t3Name, {h.t3Pay, h.t3Al, scratch.xRot, useLut ? weights.vocabLutI8 : weights.vocabCb128k, h.invPerm, logits}, p3,
              {h.nt / 32u, rows == 1 ? 1u : (useT3M8 ? rowBatches8 : rowBatches), 1}, {128, 1, 1});
  } else {
    graph.add("fv51_lmhead_t3_mask", {h.invPerm, logits}, p3, {(h.nt + 255u) / 256u, 1, 1}, {256, 1, 1});
  }
}

} // namespace splash::ops
