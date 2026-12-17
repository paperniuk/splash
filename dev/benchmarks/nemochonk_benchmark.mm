// Benchmark, parity verification, and per-pipeline GPU profiler for NemoChonk in Splash.
//
// Usage:
//   nemochonk-benchmark METALLIB GGUF_PATH
//     [--parity REF_JSON]
//     [--bench PROMPTS_JSON] [--repeats N] [--n-predict N] [--out OUT_JSON]
//     [--profile] [--chunk N] [--max-seq N] [--int8]

#include "metal/BackendInstrumentation.hpp"
#include "metal/MetalBackend.hpp"
#include "model/NemoChonk.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace splash;
using namespace splash::model;
using Clock = std::chrono::steady_clock;

namespace {

id loadJsonFile(const std::string &path) {
  NSString *nsPath = [NSString stringWithUTF8String:path.c_str()];
  NSData *data = [NSData dataWithContentsOfFile:nsPath];
  if (!data) throw std::runtime_error("failed to read JSON file: " + path);
  NSError *err = nil;
  id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
  if (!obj) {
    throw std::runtime_error("failed to parse JSON " + path + ": " +
                             std::string(err ? [[err localizedDescription] UTF8String] : "unknown"));
  }
  return obj;
}

std::vector<uint32_t> readTokenArray(NSArray *arr) {
  std::vector<uint32_t> out;
  out.reserve([arr count]);
  for (NSNumber *n in arr) out.push_back([n unsignedIntValue]);
  return out;
}

double logSoftmaxOf(std::span<const float> logits, uint32_t target) {
  float maxV = -INFINITY;
  for (float v : logits) maxV = std::max(maxV, v);
  double sumExp = 0.0;
  for (float v : logits) sumExp += std::exp(double(v - maxV));
  return double(logits[target] - maxV) - std::log(sumExp);
}

std::vector<std::pair<uint32_t, double>> topKLogProbs(std::span<const float> logits, size_t k) {
  float maxV = -INFINITY;
  for (float v : logits) maxV = std::max(maxV, v);
  double sumExp = 0.0;
  for (float v : logits) sumExp += std::exp(double(v - maxV));
  const double logZ = std::log(sumExp);

  std::vector<uint32_t> idx(logits.size());
  std::iota(idx.begin(), idx.end(), 0u);
  std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(),
                    [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
  std::vector<std::pair<uint32_t, double>> res;
  res.reserve(k);
  for (size_t i = 0; i < k; ++i) {
    const uint32_t id = idx[i];
    res.emplace_back(id, double(logits[id] - maxV) - logZ);
  }
  return res;
}

bool runParity(NemoChonkModel &model, const std::string &refPath) {
  NSDictionary *refs = loadJsonFile(refPath);
  const std::vector<std::string> order{"short", "p512", "p2500", "p6000"};
  bool allOk = true;

  std::printf("\n=== PARITY CHECK vs %s ===\n", refPath.c_str());
  for (const std::string &name : order) {
    NSString *key = [NSString stringWithUTF8String:name.c_str()];
    NSDictionary *entry = refs[key];
    if (!entry) continue;

    const std::vector<uint32_t> prompt = readTokenArray(entry[@"prompt_tokens"]);
    const std::vector<uint32_t> refSeq = readTokenArray(entry[@"all_steps_top1"]);
    NSDictionary *firstStep = entry[@"first_step"];
    const uint32_t refTop1 = [firstStep[@"id"] unsignedIntValue];
    const double refLogprob = [firstStep[@"logprob"] doubleValue];

    model.reset();
    const NemoChonkStepStats pf = model.prefill(prompt);
    const auto logits = model.logits();
    const auto top5 = topKLogProbs(logits, 5);
    const uint32_t gotTop1 = top5[0].first;
    const double gotRefLp = logSoftmaxOf(logits, refTop1);
    const double lpDiff = std::abs(gotRefLp - refLogprob);

    // Check top-5 logprob deltas against llama.cpp.
    double maxTop5Diff = 0.0;
    NSArray *refTop5 = firstStep[@"top_logprobs"];
    for (NSDictionary *item in refTop5) {
      const uint32_t tid = [item[@"id"] unsignedIntValue];
      const double rlp = [item[@"logprob"] doubleValue];
      maxTop5Diff = std::max(maxTop5Diff, std::abs(logSoftmaxOf(logits, tid) - rlp));
    }

    // Run greedy rollout for refSeq.size() tokens.
    std::vector<uint32_t> gotSeq;
    gotSeq.reserve(refSeq.size());
    uint32_t tok = gotTop1;
    gotSeq.push_back(tok);
    for (size_t s = 1; s < refSeq.size(); ++s) {
      (void)model.decode(tok);
      tok = model.argmaxToken();
      gotSeq.push_back(tok);
    }

    size_t matchCount = 0;
    for (size_t s = 0; s < refSeq.size(); ++s) {
      if (gotSeq[s] == refSeq[s]) ++matchCount;
    }

    const bool pass = (gotTop1 == refTop1) && (lpDiff < 0.05) && (matchCount >= std::min<size_t>(refSeq.size(), 8));
    allOk &= pass;
    std::printf("[%s] %-6s (prompt=%4zu): top1=%u (ref=%u) lp_diff=%.5f max_top5_lp_diff=%.5f "
                "greedy=%zu/%zu (prefill %.1f tok/s)\n",
                pass ? "PASS" : "FAIL", name.c_str(), prompt.size(), gotTop1, refTop1, lpDiff, maxTop5Diff,
                matchCount, refSeq.size(), double(prompt.size()) / pf.wallSeconds);
    if (matchCount != refSeq.size()) {
      std::printf("       ref_seq:");
      for (uint32_t t : refSeq) std::printf(" %u", t);
      std::printf("\n       got_seq:");
      for (uint32_t t : gotSeq) std::printf(" %u", t);
      std::printf("\n");
    }
  }
  return allOk;
}

void printProfileTable(const char *title, const std::vector<metal::DispatchTiming> &timings, double fusedMs) {
  struct Agg {
    uint64_t count = 0;
    double ms = 0.0;
  };
  std::map<std::string, Agg> byPipe;
  double totalMs = 0.0;
  for (const auto &d : timings) {
    const double ms = d.gpuSeconds * 1e3;
    byPipe[d.pipelineName].count++;
    byPipe[d.pipelineName].ms += ms;
    totalMs += ms;
  }
  std::vector<std::pair<std::string, Agg>> sorted(byPipe.begin(), byPipe.end());
  std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) { return a.second.ms > b.second.ms; });

  std::printf("\n=== GPU PROFILE: %s ===\n", title);
  std::printf("Fused GPU time: %.2f ms | Sum of isolated dispatches: %.2f ms (%zu dispatches)\n",
              fusedMs, totalMs, timings.size());
  std::printf("%-48s %6s %9s %7s\n", "Pipeline", "Count", "GPU ms", "Share");
  for (const auto &[name, agg] : sorted) {
    std::printf("%-48s %6llu %9.3f %6.1f%%\n", name.c_str(), agg.count, agg.ms,
                totalMs > 0.0 ? (100.0 * agg.ms / totalMs) : 0.0);
  }
}

void runProfile(metal::MetalBackend &backend, NemoChonkModel &model, const std::vector<uint32_t> &longPrompt) {
  // 1) Dense prefill chunk (512 tokens at pos 0)
  const size_t nDense = std::min<size_t>(model.options().maxChunkRows, longPrompt.size());
  std::span<const uint32_t> denseChunk(longPrompt.data(), nDense);

  model.reset();
  const auto fusedDense = model.prefill(denseChunk); // warmup + fused timing
  model.reset();
  const auto fusedDense2 = model.prefill(denseChunk);

  model.reset();
  metal::BackendInstrumentation::setDispatchProfiling(backend, true);
  (void)model.prefill(denseChunk);
  auto denseTimings = metal::BackendInstrumentation::takeDispatchProfile(backend);
  metal::BackendInstrumentation::setDispatchProfiling(backend, false);
  printProfileTable("Prefill 512 tokens (dense DSA, pos 0..511)", denseTimings, fusedDense2.gpuSeconds * 1e3);

  // 2) Decode at pos 512 (dense DSA)
  const uint32_t tok0 = model.argmaxToken();
  const auto fusedDecDense = model.decode(tok0);
  metal::BackendInstrumentation::setDispatchProfiling(backend, true);
  (void)model.decode(model.argmaxToken());
  auto decDenseTimings = metal::BackendInstrumentation::takeDispatchProfile(backend);
  metal::BackendInstrumentation::setDispatchProfiling(backend, false);
  printProfileTable("Decode 1 token (dense DSA, pos ~513)", decDenseTimings, fusedDecDense.gpuSeconds * 1e3);

  // 3) Sparse prefill chunk & sparse decode (if longPrompt > 2560 tokens)
  if (longPrompt.size() >= 2560 + nDense) {
    model.reset();
    (void)model.prefill(std::span<const uint32_t>(longPrompt.data(), 2560));
    std::span<const uint32_t> sparseChunk(longPrompt.data() + 2560, nDense);
    const auto fusedSparse = model.prefill(sparseChunk);

    model.reset();
    (void)model.prefill(std::span<const uint32_t>(longPrompt.data(), 2560));
    metal::BackendInstrumentation::setDispatchProfiling(backend, true);
    (void)model.prefill(sparseChunk);
    auto sparseTimings = metal::BackendInstrumentation::takeDispatchProfile(backend);
    metal::BackendInstrumentation::setDispatchProfiling(backend, false);
    printProfileTable("Prefill 512 tokens (sparse top-2048 DSA, pos 2560..3071)", sparseTimings,
                      fusedSparse.gpuSeconds * 1e3);

    const auto fusedDecSparse = model.decode(model.argmaxToken());
    metal::BackendInstrumentation::setDispatchProfiling(backend, true);
    (void)model.decode(model.argmaxToken());
    auto decSparseTimings = metal::BackendInstrumentation::takeDispatchProfile(backend);
    metal::BackendInstrumentation::setDispatchProfiling(backend, false);
    printProfileTable("Decode 1 token (sparse top-2048 DSA, pos ~3073)", decSparseTimings,
                      fusedDecSparse.gpuSeconds * 1e3);
  }
  (void)fusedDense;
}

double medianOf(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void runBenchmark(NemoChonkModel &model, const std::string &promptsPath, uint32_t repeats,
                  uint32_t nPredict, const std::string &outPath) {
  NSDictionary *prompts = loadJsonFile(promptsPath);
  const std::vector<std::string> sizes{"512", "2048", "6000"};

  // Warmup (compile all Metal pipelines for both prefill and decode).
  {
    NSArray *arr = prompts[@"512"];
    const std::vector<uint32_t> wToks = readTokenArray(arr);
    model.reset();
    (void)model.prefill(wToks);
    uint32_t t = model.argmaxToken();
    for (int i = 0; i < 4; ++i) {
      (void)model.decode(t);
      t = model.argmaxToken();
    }
  }

  std::printf("\n=== BENCHMARK (repeats=%u, n_predict=%u, chunk=%u, int8=%s, ane_mixer=%s, ane_ffn=%s) ===\n",
              repeats, nPredict, model.options().maxChunkRows,
              model.options().int8Activations == ops::Int8Activations::On ? "on" : "off",
              model.aneMixer() ? "on" : "off", model.aneFfn() ? "on" : "off");

  NSMutableArray *jsonResults = [NSMutableArray array];

  for (const std::string &szKey : sizes) {
    NSArray *arr = prompts[[NSString stringWithUTF8String:szKey.c_str()]];
    if (!arr) continue;
    const std::vector<uint32_t> toks = readTokenArray(arr);

    std::vector<double> pfRates, ttfts, decRates, decGpuRates;
    NSMutableArray *runsJson = [NSMutableArray array];

    for (uint32_t r = 0; r < repeats; ++r) {
      model.reset();
      const auto t0 = Clock::now();
      const NemoChonkStepStats pf = model.prefill(toks);
      const double pfWall = std::chrono::duration<double>(Clock::now() - t0).count();
      uint32_t nextTok = model.argmaxToken();

      // Match llama.cpp eval timing: nPredict - 1 decode steps produce tokens 2..nPredict
      // (first token came from prefill). Report both nPredict-1 wall tok/s and GPU tok/s.
      const uint32_t decSteps = nPredict > 1 ? (nPredict - 1) : 1;
      double decGpu = 0.0;
      const auto d0 = Clock::now();
      for (uint32_t s = 0; s < decSteps; ++s) {
        const NemoChonkStepStats ds = model.decode(nextTok);
        decGpu += ds.gpuSeconds;
        nextTok = model.argmaxToken();
      }
      const double decWall = std::chrono::duration<double>(Clock::now() - d0).count();

      const double pfTokS = double(toks.size()) / pfWall;
      const double decTokS = double(decSteps) / decWall;
      const double decGpuTokS = double(decSteps) / decGpu;
      pfRates.push_back(pfTokS);
      ttfts.push_back(pfWall);
      decRates.push_back(decTokS);
      decGpuRates.push_back(decGpuTokS);

      std::printf("  size=%-4s (n=%4zu) rep=%u: prefill=%.2f tok/s (ttft=%.2fs, gpu=%.2fs) | "
                  "decode=%.2f tok/s (gpu=%.2f tok/s)\n",
                  szKey.c_str(), toks.size(), r + 1, pfTokS, pfWall, pf.gpuSeconds, decTokS, decGpuTokS);
      [runsJson addObject:@{
        @"prompt_n": @(toks.size()),
        @"prefill_tok_s": @(std::round(pfTokS * 100.0) / 100.0),
        @"ttft_s": @(std::round(pfWall * 100.0) / 100.0),
        @"prefill_gpu_s": @(std::round(pf.gpuSeconds * 1000.0) / 1000.0),
        @"decode_tok_s": @(std::round(decTokS * 100.0) / 100.0),
        @"decode_gpu_tok_s": @(std::round(decGpuTokS * 100.0) / 100.0),
        @"generated": @(nPredict),
      }];
    }

    const double medPf = medianOf(pfRates);
    const double medTtft = medianOf(ttfts);
    const double medDec = medianOf(decRates);
    const double medDecGpu = medianOf(decGpuRates);
    std::printf("MEDIAN size=%-4s (n=%4zu): prefill=%.2f tok/s (ttft=%.2fs) | decode=%.2f tok/s (gpu=%.2f tok/s)\n",
                szKey.c_str(), toks.size(), medPf, medTtft, medDec, medDecGpu);

    [jsonResults addObject:@{
      @"size_arg": @(std::stoi(szKey)),
      @"prompt_n": @(toks.size()),
      @"prefill_tok_s": @(std::round(medPf * 100.0) / 100.0),
      @"ttft_s": @(std::round(medTtft * 100.0) / 100.0),
      @"decode_tok_s": @(std::round(medDec * 100.0) / 100.0),
      @"decode_gpu_tok_s": @(std::round(medDecGpu * 100.0) / 100.0),
      @"runs": runsJson,
    }];
  }

  if (!outPath.empty()) {
    NSError *err = nil;
    NSData *data = [NSJSONSerialization dataWithJSONObject:jsonResults
                                                   options:NSJSONWritingPrettyPrinted
                                                     error:&err];
    if (!data) throw std::runtime_error("failed to serialize benchmark JSON");
    if (![data writeToFile:[NSString stringWithUTF8String:outPath.c_str()] atomically:YES])
      throw std::runtime_error("failed to write benchmark JSON to " + outPath);
    std::printf("Wrote benchmark results to %s\n", outPath.c_str());
  }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 3) {
        std::fprintf(stderr, "usage: %s METALLIB GGUF_PATH [--parity REF] [--bench PROMPTS] "
                             "[--repeats N] [--n-predict N] [--out JSON] [--profile] [--chunk N] [--int8]\n",
                     argv[0]);
        return 2;
      }
      const std::string metallibPath = argv[1];
      const std::string ggufPath = argv[2];
      std::string parityPath, benchPath, outPath;
      uint32_t repeats = 3;
      uint32_t nPredict = 128;
      bool doProfile = false;
      NemoChonkOptions opts{};

      for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--parity" && i + 1 < argc) parityPath = argv[++i];
        else if (arg == "--bench" && i + 1 < argc) benchPath = argv[++i];
        else if (arg == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (arg == "--repeats" && i + 1 < argc) repeats = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--n-predict" && i + 1 < argc) nPredict = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--chunk" && i + 1 < argc) opts.maxChunkRows = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--max-seq" && i + 1 < argc) opts.maxSeqLen = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--int8") opts.int8Activations = ops::Int8Activations::On;
        else if (arg == "--no-ane-mixer") opts.aneMixer = false;
        else if (arg == "--ane-mixer") opts.aneMixer = true;
        else if (arg == "--ane-gdp-moe-blocks" && i + 1 < argc)
          opts.aneGdpMoeBlocks = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--ane-gdp-dense-blocks" && i + 1 < argc)
          opts.aneGdpDenseBlocks = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--no-ane-dsa-moe") opts.aneDsaMoe = false;
        else if (arg == "--no-ane-ffn") opts.aneFfn = false;
        else if (arg == "--ane-ffn") opts.aneFfn = true;
        else if (arg == "--ane-ffn-cols" && i + 1 < argc)
          opts.aneFfnBlockCols = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--ane-dense-ffn-blocks" && i + 1 < argc)
          opts.aneDenseFfnBlocks = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--ane-shared-ffn-blocks" && i + 1 < argc)
          opts.aneSharedFfnBlocks = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--ane-min-rows" && i + 1 < argc)
          opts.aneMinRows = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--profile") doProfile = true;
        else {
          std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
          return 2;
        }
      }

      metal::MetalBackend backend(metallibPath);
      const auto &caps = backend.capabilities();
      std::printf("Device: %s (Apple%u, %u cores)\n", caps.deviceName.c_str(),
                  caps.appleGpuFamily, caps.plannedGpuCores());

      const auto tLoad = Clock::now();
      NemoChonkModel model(backend, ggufPath, opts);
      const double loadS = std::chrono::duration<double>(Clock::now() - tLoad).count();
      const auto mem = backend.memoryStats();
      std::printf("Loaded NemoChonk in %.2fs | weights=%.2f GiB state=%.1f MiB scratch=%.1f MiB "
                  "ane=%.2f GiB (mixer=%u, ffn=%u blocks) | Metal allocated=%.2f GiB (device=%.2f GiB)\n",
                  loadS, double(model.weightBytes()) / (1024.0 * 1024.0 * 1024.0),
                  double(model.stateBytes()) / (1024.0 * 1024.0),
                  double(model.scratchBytes()) / (1024.0 * 1024.0),
                  double(model.aneBytes()) / (1024.0 * 1024.0 * 1024.0),
                  model.aneMixer() ? model.aneMixer()->totalBlocks() : 0u,
                  model.aneFfn() ? model.aneFfn()->totalBlocks() : 0u,
                  double(mem.allocatedBytes) / (1024.0 * 1024.0 * 1024.0),
                  double(mem.deviceCurrentAllocatedBytes) / (1024.0 * 1024.0 * 1024.0));

      int exitCode = 0;
      if (!parityPath.empty()) {
        if (!runParity(model, parityPath)) exitCode = 1;
      }
      if (!benchPath.empty()) {
        runBenchmark(model, benchPath, repeats, nPredict, outPath);
      }
      if (doProfile) {
        std::vector<uint32_t> profPrompt;
        if (!benchPath.empty()) {
          NSDictionary *p = loadJsonFile(benchPath);
          profPrompt = readTokenArray(p[@"6000"]);
        } else {
          profPrompt.assign(3200, 1032u);
        }
        runProfile(backend, model, profPrompt);
      }
      if (const auto *ane = model.aneMixer()) {
        const auto &s = ane->served();
        std::printf("ANE mixer summary: commands=%llu evals=%llu ane_total=%.1f ms (%.2f ms/eval)\n",
                    s.commands, s.evaluations, s.milliseconds,
                    s.evaluations ? (s.milliseconds / double(s.evaluations)) : 0.0);
      }
      if (const auto *ffn = model.aneFfn()) {
        const auto &s = ffn->served();
        std::printf("ANE FFN summary:   commands=%llu evals=%llu ane_total=%.1f ms (%.2f ms/eval)\n",
                    s.commands, s.evaluations, s.milliseconds,
                    s.evaluations ? (s.milliseconds / double(s.evaluations)) : 0.0);
      }
      return exitCode;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "nemochonk-benchmark error: %s\n", e.what());
      return 1;
    }
  }
}
