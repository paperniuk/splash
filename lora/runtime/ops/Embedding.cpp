#include "ops/Embedding.hpp"

#include "metal/abi/Embedding.h"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/LoRA.h"
#include "metal/abi/Gguf.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {

StoredRows::StoredRows(metal::MetalBuffer rows, uint32_t formatId) : rows(std::move(rows)), formatId(formatId) {
  if (formatId >= GGUF_FMT_COUNT) throw std::invalid_argument("unsupported embedding format");
}
const QuantFormat &StoredRows::format() const noexcept { return kQuantFormats[formatId]; }

void Embedding::add(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                    const EmbeddingWeights &table, metal::MetalBuffer output,
                    uint32_t rows) {
  if (!rows || !table.outputSize || !table.inputSize)
    throw std::invalid_argument("invalid embedding shape");
  // Every gather reads `rows` token ids and writes `rows` bf16 rows of the table's width.
  requireBytes(tokens, uint64_t{rows} * sizeof(uint32_t), "embedding token");
  requireBytes(output, uint64_t{rows} * table.inputSize * sizeof(uint16_t), "embedding output");
  const StoredRows &stored = table.rows();
  const QuantFormat &format = stored.format();
  // Every token's row as stored, which the gather reads (kernels/shared/embedding.metal).
  const uint64_t rowBytes = quant_stored_row_bytes(stored.formatId, table.inputSize);
  if (!rowBytes) throw std::invalid_argument("token rows take whole blocks of their format");
  requireBytes(stored.rows, uint64_t{table.outputSize} * rowBytes, "token table");
  const GgufEmbedParams params{rows, table.outputSize, table.inputSize};
  if (table.rotation) {
    // One threadgroup per rotation block of a row, which gathers the block
    // and inverts its rotation in fp32 (kernels/shared/gguf_rotation.metal).
    if (stored.formatId != GGUF_FMT_PQ20 || table.inputSize % GGUF_ROTATION_BLOCK)
      throw std::invalid_argument("a rotated token table takes PQ2_0 rows of whole rotation blocks");
    requireBytes(table.rotation.signs, table.inputSize, "embedding rotation sign");
    graph.add("gguf_embed_rotated_pq20", {std::move(tokens), stored.rows, table.rotation.signs, std::move(output)},
              params, {table.inputSize / GGUF_ROTATION_BLOCK, rows, 1}, {GGUF_ROTATION_THREADS, 1, 1});
    return;
  }
  graph.add(std::string("gguf_embed_") + format.name, {std::move(tokens), stored.rows, std::move(output)}, params,
            {(rows * table.inputSize + 255) / 256, 1, 1}, {256, 1, 1});
}

void Embedding::addLoRA(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                        const LoRAMatrices &pair, metal::MetalBuffer output,
                        uint32_t rowBegin, uint32_t rowEnd) {
  if (rowEnd <= rowBegin || !pair.rank || !pair.input || !pair.output ||
      tokens.sizeBytes() < uint64_t{rowEnd} * sizeof(uint32_t) ||
      output.sizeBytes() < uint64_t{rowEnd} * pair.output * sizeof(uint16_t))
    throw std::invalid_argument("invalid embedding LoRA row range or buffers");
  const LoRAEmbeddingParams params{rowEnd - rowBegin, rowBegin, pair.input, pair.output,
                                   pair.rank, pair.aType, pair.bType, pair.scale,
                                   uint32_t{static_cast<bool>(pair.doraFactor) && !pair.embeddingDoraPerToken}};
  if (pair.embeddingDoraPerToken) {
    requireBytes(pair.doraFactor, uint64_t{pair.input} * sizeof(float), "MLX DoRA embedding magnitude");
    graph.add("lora_embedding_dora_row",
              {std::move(tokens), pair.a, pair.b, std::move(output), pair.doraFactor},
              params, {params.rows, 1, 1}, {128, 1, 1});
    return;
  }
  graph.add("lora_embedding", {std::move(tokens), pair.a, pair.b, std::move(output),
                               pair.doraFactor ? pair.doraFactor : pair.b},
            params, {(uint64_t{params.rows} * pair.output + 255) / 256, 1, 1});
}

void Embedding::addFull(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                        metal::MetalBuffer weight, metal::MetalBuffer output,
                        uint32_t rows, uint32_t vocabulary, uint32_t hidden,
                        uint32_t dtype) {
  if (!rows || !vocabulary || !hidden || dtype > 2)
    throw std::invalid_argument("invalid full embedding override dimensions or dtype");
  requireBytes(tokens, uint64_t{rows} * sizeof(uint32_t), "full embedding token");
  requireBytes(weight, uint64_t{vocabulary} * hidden * (dtype == 0 ? 4 : 2),
               "full embedding weight");
  requireBytes(output, uint64_t{rows} * hidden * sizeof(uint16_t), "full embedding output");
  const LoRAFullEmbeddingParams params{rows, vocabulary, hidden, dtype, 0};
  graph.add("lora_embedding_full", {std::move(tokens), std::move(weight), std::move(output)},
            params, {(uint64_t{rows} * hidden + 255) / 256, 1, 1});
}

void Embedding::addSparse(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                          metal::MetalBuffer selectedRows, metal::MetalBuffer tokenToRow,
                          metal::MetalBuffer output, uint32_t rowBegin, uint32_t rowEnd,
                          uint32_t count, uint32_t hidden, uint32_t dtype) {
  if (rowEnd <= rowBegin || !count || !hidden || dtype > 2)
    throw std::invalid_argument("invalid trainable token rows or dtype");
  requireBytes(tokens, uint64_t{rowEnd} * sizeof(uint32_t), "trainable token IDs");
  requireBytes(selectedRows, uint64_t{count} * hidden * (dtype == 0 ? 4 : 2),
               "trainable token values");
  requireBytes(tokenToRow, uint64_t{count} * sizeof(uint32_t) * 2, "trainable token map");
  requireBytes(output, uint64_t{rowEnd} * hidden * sizeof(uint16_t), "trainable token output");
  const LoRASparseEmbeddingParams params{rowEnd - rowBegin, rowBegin, count, hidden, dtype};
  graph.add("lora_embedding_sparse",
            {std::move(tokens), std::move(selectedRows), std::move(tokenToRow), std::move(output)},
            params, {(uint64_t{params.rows} * hidden + 255) / 256, 1, 1});
}

void Embedding::addDraftMaskRows(metal::CommandGraph &graph, metal::MetalBuffer mask, metal::MetalBuffer rows,
                                 uint32_t width, uint32_t lanes) {
  if (!width || !lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid draft mask rows");
  requireBytes(mask, uint64_t{width} * sizeof(uint16_t), "draft mask embedding");
  requireBytes(rows, uint64_t{lanes} * SPLASH_DRAFT_QUERY_ROWS * width * sizeof(uint16_t), "draft input row");
  const DraftMaskRowsParams params{width};
  graph.add("draft_mask_rows", {std::move(mask), std::move(rows)}, params,
            {(width + 255) / 256, SPLASH_DRAFT_QUERY_ROWS - 1, lanes}, {256, 1, 1});
}

} // namespace splash::ops
