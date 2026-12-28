// Standalone greedy decode & prefill benchmark tool for cross-engine parity verification.
//
// Usage:
//   neutrino-greedy METALLIB MODEL_ROOT --prompt FILE --max-new-tokens N
//                   [--kv-format int8] [--step-rows auto|1] [--prefill-only]

#include "engine/MemoryGovernor.hpp"
#include "engine/Types.hpp"
#include "metal/BackendInstrumentation.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "model/SsdReaders.hpp"
#include "ops/PageStorage.hpp"
#include "tools/LoadOptions.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

std::vector<uint32_t> readTokens(const std::filesystem::path &path) {
  std::ifstream input(path);
  if (!input) throw std::invalid_argument("cannot open --prompt " + path.string());
  std::vector<uint32_t> ids;
  for (uint32_t id = 0; input >> id;) ids.push_back(id);
  if (ids.empty() || !input.eof()) throw std::invalid_argument("invalid token id file: " + path.string());
  return ids;
}

std::vector<uint32_t> pageRange(uint32_t first, uint32_t count) {
  std::vector<uint32_t> result(count);
  for (uint32_t i = 0; i < count; ++i) result[i] = first + i;
  return result;
}

struct Lane final {
  uint64_t id = 1;
  uint32_t stateLane = 0;
  uint64_t position = 0;
  std::vector<uint32_t> pages;
  std::vector<std::vector<uint32_t>> windows;
  uint64_t pageTableRevision = 1;
  uint32_t firstChanged = 0;
  uint32_t windowFrom = 0;
};

void cutWindow(Lane &lane, uint32_t windowPages) {
  if (!windowPages) return;
  const auto blocks = static_cast<uint32_t>(lane.position / kv::kPageTokens);
  const uint32_t start = blocks - std::min(blocks, windowPages);
  if (start <= lane.windowFrom) return;
  for (std::vector<uint32_t> &table : lane.windows)
    std::fill(table.begin() + lane.windowFrom, table.begin() + start, kv::kAbsentPage);
  ++lane.pageTableRevision;
  lane.firstChanged = lane.windowFrom;
  lane.windowFrom = start;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 3) {
        std::cerr << "usage: neutrino-greedy METALLIB MODEL_ROOT --prompt FILE "
                     "[--max-new-tokens N] [--kv-format int8] [--step-rows auto|1] [--prefill-only]\n";
        return 2;
      }
      const std::filesystem::path metallib(argv[1]);
      const std::filesystem::path root(argv[2]);
      std::filesystem::path promptPath;
      uint32_t maxNewTokens = 16;
      kv::Format format = kv::Format::Int8;
      std::optional<uint32_t> stepRows;
      bool prefillOnly = false;
      bool warm = true;

      for (int i = 3; i < argc; ++i) {
        const std::string_view opt(argv[i]);
        if (opt == "--prefill-only") {
          prefillOnly = true;
        } else if (opt == "--no-warm") {
          warm = false;
        } else if (i + 1 >= argc) {
          throw std::invalid_argument(std::string(opt) + " requires a value");
        } else if (opt == "--prompt") {
          promptPath = argv[++i];
        } else if (opt == "--max-new-tokens") {
          maxNewTokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (opt == "--kv-format") {
          const auto parsed = kv::parseFormat(argv[++i]);
          if (!parsed) throw std::invalid_argument("invalid --kv-format");
          format = *parsed;
        } else if (opt == "--step-rows") {
          const std::string_view v(argv[++i]);
          if (v == "auto") stepRows.reset();
          else stepRows = static_cast<uint32_t>(std::stoul(std::string(v)));
        } else {
          throw std::invalid_argument("unknown option: " + std::string(opt));
        }
      }
      if (promptPath.empty()) throw std::invalid_argument("--prompt is required");
      const std::vector<uint32_t> prompt = readTokens(promptPath);
      const uint32_t requestMaxTokens = std::max(2u, prefillOnly ? 2u : maxNewTokens);

      const model::ModelDescriptor descriptor = model::inspectModelRoot(root);
      metal::MetalBackend backend(metallib);
      model::ModelLoadOptions loadOptions;
      loadOptions.readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      loadOptions.lanes = 1;
      loadOptions.verifyRows = model::VerifyRows::Auto;
      ops::ExecutionPlans operators(backend.capabilities(), descriptor.activations(std::nullopt));
      tools::StreamedSettings streamed;
      tools::planStreamedParts(backend, root, descriptor, operators, format, ops::GdnStateFormat::Float32, 0, streamed,
                               loadOptions);
      model::LoadedModel loaded = tools::loadModel(backend, root, descriptor, loadOptions);

      const kv::Layout kvLayout = loaded.targetKvLayout(format);
      const uint32_t extentPages = kvLayout.maximumExtentPages();
      const uint32_t pagesPerLane =
          (static_cast<uint32_t>(prompt.size()) + requestMaxTokens + model::ExecutionLimits::targetVerifyRows) /
              kv::kPageTokens +
          4;
      const uint32_t blockPages = kvLayout.blockPages();
      const uint32_t pageCount =
          std::max((pagesPerLane * blockPages + extentPages - 1) / extentPages * extentPages,
                   model::ExecutionLimits::runwayPages(extentPages, 1, blockPages));

      MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1, queryHostMemory, 0);
      const MemoryGovernor::Scope scope(governor, governor.ledger().open({.cls = ClaimClass::Floor}));
      kv::PageStorage pages(backend, governor.allocationAdmission(), kvLayout, pageCount, extentPages);
      for (uint32_t extent = 0; extent < pageCount / extentPages; ++extent) {
        if (!pages.allocateExtent(extent)) throw std::runtime_error("failed to allocate KV extent");
      }
      model::QwenStateStorage states(backend, governor.allocationAdmission(),
                                     loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
      model::RuntimeContext ctx{backend, loaded, pages, states, operators};
      ctx.lanes = 1;
      ctx.joinsExperts = tools::servedJoinsExperts(operators);
      model::Runtime executor(ctx);
      model::RuntimeInstrumentation::forceStepRows(executor, stepRows);

      const uint32_t windowPages = kvLayout.windowUnitPages() ? kvLayout.windowPages() : 0;
      auto makeLane = [&]() {
        Lane lane;
        lane.pages = pageRange(0, pagesPerLane);
        for (uint32_t t = 1; t < blockPages; ++t) lane.windows.push_back(pageRange(t * pagesPerLane, pagesPerLane));
        return lane;
      };

      auto runPrefill = [&](Lane &lane, const std::vector<uint32_t> &toks, std::vector<uint32_t> &generated) {
        EngineRequest req;
        req.id = lane.id;
        req.prompt = toks;
        req.maxNewTokens = requestMaxTokens;
        req.sampling.temperature = 0.0f;
        executor.beginColdRequest(req.modelView(), lane.stateLane);
        uint32_t offset = 0;
        while (offset < toks.size()) {
          const uint32_t count =
              std::min<uint32_t>(model::ExecutionLimits::prefillTokenBudget, static_cast<uint32_t>(toks.size()) - offset);
          BatchPlan plan{.kind = WorkKind::Prefill,
                         .items = {{lane.id, count, offset}},
                         .decodeStage = DecodeStage::Regular};
          lane.position = offset;
          cutWindow(lane, windowPages);
          ModelBatchItem item{lane.id, offset, count, lane.pages, lane.pageTableRevision};
          item.pageTableFirstChanged = lane.firstChanged;
          item.windowTables = lane.windows;
          item.inputTokens = std::span<const uint32_t>(toks).subspan(offset, count);
          auto res = executor.prefill(plan, std::span<const ModelBatchItem>(&item, 1));
          if (res.size() != 1 || res[0].consumedPromptTokens != count)
            throw std::runtime_error("prefill consumed wrong row count");
          if (!res[0].failure.empty()) throw std::runtime_error(res[0].failure);
          for (uint32_t t : res[0].outputTokens) generated.push_back(t);
          offset += count;
        }
        lane.position = toks.size();
      };

      if (warm) {
        Lane w = makeLane();
        std::vector<uint32_t> tmp;
        const std::vector<uint32_t> warmPrompt(prompt.begin(),
                                               prompt.begin() + std::min<size_t>(prompt.size(), 64));
        runPrefill(w, warmPrompt, tmp);
        executor.end(w.id);
      }

      Lane lane = makeLane();
      std::vector<uint32_t> generated;
      const double gpuBefore = executor.telemetry().totalPrefillGpuSeconds;
      const auto t0 = std::chrono::steady_clock::now();
      runPrefill(lane, prompt, generated);
      const auto t1 = std::chrono::steady_clock::now();
      const double prefillGpuMs = (executor.telemetry().totalPrefillGpuSeconds - gpuBefore) * 1e3;
      const double prefillWallMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

      std::vector<double> decodeGpuMs;
      std::vector<double> decodeWallMs;
      if (!prefillOnly) {
        while (generated.size() < maxNewTokens) {
          cutWindow(lane, windowPages);
          BatchPlan plan{.kind = WorkKind::Decode, .items = {{lane.id, 0, 0}}, .decodeStage = DecodeStage::Regular};
          ModelBatchItem item{lane.id, lane.position, 0, lane.pages, lane.pageTableRevision};
          item.pageTableFirstChanged = lane.firstChanged;
          item.windowTables = lane.windows;
          const auto d0 = std::chrono::steady_clock::now();
          auto res = executor.decode(plan, std::span<const ModelBatchItem>(&item, 1));
          const auto d1 = std::chrono::steady_clock::now();
          if (res.size() != 1) throw std::runtime_error("decode width mismatch");
          if (!res[0].failure.empty()) throw std::runtime_error(res[0].failure);
          decodeGpuMs.push_back(executor.telemetry().lastDecodeGpuSeconds * 1e3);
          decodeWallMs.push_back(std::chrono::duration<double, std::milli>(d1 - d0).count());
          for (uint32_t t : res[0].outputTokens) {
            if (generated.size() < maxNewTokens) generated.push_back(t);
          }
          lane.position += res[0].outputTokens.size() - res[0].outputTokensWithoutKv;
          if (res[0].finished) break;
        }
      }
      executor.end(lane.id);

      std::printf("{\"prompt_tokens\": %zu, \"prefill_gpu_ms\": %.3f, \"prefill_wall_ms\": %.3f, "
                  "\"prefill_tok_s\": %.2f, \"generated_tokens\": [",
                  prompt.size(), prefillGpuMs, prefillWallMs,
                  static_cast<double>(prompt.size()) / (prefillWallMs / 1e3));
      for (size_t i = 0; i < generated.size(); ++i)
        std::printf("%s%u", i ? ", " : "", generated[i]);
      std::printf("], \"decode_gpu_ms\": [");
      for (size_t i = 0; i < decodeGpuMs.size(); ++i)
        std::printf("%s%.3f", i ? ", " : "", decodeGpuMs[i]);
      std::printf("], \"decode_wall_ms\": [");
      for (size_t i = 0; i < decodeWallMs.size(); ++i)
        std::printf("%s%.3f", i ? ", " : "", decodeWallMs[i]);
      std::printf("]}\n");
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "neutrino-greedy: " << error.what() << '\n';
      return 1;
    }
  }
}
