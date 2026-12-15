#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// One logical projection over contiguous rows. A and B use PEFT's row-major
// shapes [rank,input] and [output,rank]. The output may be a slice of a
// fused Splash projection; its stride stays the whole fused row width.
struct LoRAParams {
  uint32_t rows;
  uint32_t inputSize;
  uint32_t outputSize;
  uint32_t rank;
  uint32_t inputStride;
  uint32_t outputStride;
  uint32_t outputOffset;
  uint32_t aType; // 0 F32, 1 BF16, 2 F16
  uint32_t bType;
  float scale;
  uint32_t gdnHeadDimension; // 0 for ordinary row-major input, else grouped logical to tiled physical
  uint32_t gdnKeyHeads;
  uint32_t gdnValueHeads;
  uint32_t rowOffset; // original row when a range uses full input/output buffers
  uint32_t blockDiagonalA; // 1 for dense, otherwise rank/input partitions
  uint32_t blockDiagonalB; // 1 for dense, otherwise output/rank partitions
  uint32_t biasType;
  uint32_t hasBias;
  uint32_t baseBiasType;
  uint32_t hasBaseBias;
  uint32_t hasDora;
  uint32_t qaloraGroupSize;
};

static_assert(sizeof(LoRAParams) == 88, "LoRA parameter layout changed");

#define LORA_ARROW_MAX_TASKS 32u
// Arrow's task factors and dominant input prototypes are packed task-major in
// F32. The down pass writes one score and rank values per row and task; the
// up pass selects top-k tasks from those scores for each output row.
struct LoRAArrowParams {
  uint32_t rows;
  uint32_t inputSize;
  uint32_t outputSize;
  uint32_t rank;
  uint32_t inputStride;
  uint32_t outputStride;
  uint32_t outputOffset;
  uint32_t taskCount;
  uint32_t topK;
  uint32_t rowOffset;
  uint32_t gdnHeadDimension;
  uint32_t gdnKeyHeads;
  uint32_t gdnValueHeads;
  float temperature;
  float scale[LORA_ARROW_MAX_TASKS];
};
static_assert(sizeof(LoRAArrowParams) == 184, "Arrow parameter layout changed");

// A logical range of output rows from a packed GDN alpha/beta segment.
struct LoRAPackedProjectionParams {
  uint32_t rows, inputSize, outputSize, firstOutput, format;
};
static_assert(sizeof(LoRAPackedProjectionParams) == 20, "packed projection parameter layout changed");

// Preparation-time DoRA norm. One threadgroup handles one logical output
// row of a base segment; the F32 magnitude buffer becomes magnitude/norm.
// baseLayout: 0 F32 rows, 1 BF16 rows, 2 repacked quantized planes,
// 3 native quantized rows.
struct LoRADoraNormParams {
  uint32_t outputSize;
  uint32_t inputSize;
  uint32_t rank;
  uint32_t aType;
  uint32_t bType;
  float scale;
  uint32_t blockDiagonalA;
  uint32_t blockDiagonalB;
  uint32_t baseLayout;
  uint32_t baseFormat;
  uint32_t baseRowOffset;
  uint32_t gdnHeadDimension;
  uint32_t gdnKeyHeads;
  uint32_t gdnValueHeads;
  uint32_t biasType;
  uint32_t hasBias;
  uint32_t rotatedBiasBasis;
  uint32_t hasExpertScale;
  uint32_t expertScaleIndex;
};
static_assert(sizeof(LoRADoraNormParams) == 76, "DoRA norm parameter layout changed");

struct LoRAEmbeddingParams {
  uint32_t rows;
  uint32_t rowOffset;
  uint32_t vocabulary;
  uint32_t hidden;
  uint32_t rank;
  uint32_t aType;
  uint32_t bType;
  float scale;
  uint32_t hasDoraColumn;
};
static_assert(sizeof(LoRAEmbeddingParams) == 36, "LoRA embedding parameter layout changed");

struct LoRAFullEmbeddingParams {
  uint32_t rows;
  uint32_t vocabulary;
  uint32_t hidden;
  uint32_t dtype;
  uint32_t outputStride;
};
static_assert(sizeof(LoRAFullEmbeddingParams) == 20, "full embedding parameter layout changed");

struct LoRAHeadTailParams {
  uint32_t rows;
  uint32_t vocabulary;
  uint32_t firstUnwritten;
};
static_assert(sizeof(LoRAHeadTailParams) == 12, "head tail parameter layout changed");

struct LoRASparseEmbeddingParams {
  uint32_t rows;
  uint32_t rowOffset;
  uint32_t count;
  uint32_t hidden;
  uint32_t dtype;
};
static_assert(sizeof(LoRASparseEmbeddingParams) == 20, "sparse embedding parameter layout changed");

struct LoRASparseHeadParams {
  uint32_t rows;
  uint32_t rowOffset;
  uint32_t count;
  uint32_t hidden;
  uint32_t vocabulary;
  uint32_t dtype;
};
static_assert(sizeof(LoRASparseHeadParams) == 24, "sparse head parameter layout changed");

struct LoRADoraEmbeddingNormParams {
  uint32_t vocabulary;
  uint32_t hidden;
  uint32_t rank;
  uint32_t aType;
  uint32_t bType;
  float scale;
  uint32_t baseFormat;
};
static_assert(sizeof(LoRADoraEmbeddingNormParams) == 28, "DoRA embedding norm parameter layout changed");

// Per-layer table: three projections (gate, up, down), each indexed by
// logical routed expert followed by the shared expert's slices. Zero rank means no
// adapter for that projection. Offsets address the layer's packed A/B bytes.
struct LoRAExpertEntry {
  uint64_t aOffset;
  uint64_t bOffset;
  uint32_t rank;
  uint32_t inputSize;
  uint32_t outputSize;
  uint32_t aRowStride; // source A row width, including shared-slice columns
  uint32_t aColumnOffset;
  uint32_t bRowStride; // source B output-row width, including packed experts
  uint32_t aType;
  uint32_t bType;
  float scale;
  uint32_t blockDiagonalA;
  uint32_t blockDiagonalB;
  uint64_t biasOffset;
  uint32_t biasType;
  uint32_t hasBias;
  uint64_t baseBiasOffset;
  uint32_t baseBiasType;
  uint32_t hasBaseBias;
  uint64_t doraFactorOffset;
  uint32_t hasDora;
  uint32_t qaloraGroupSize;
};
static_assert(sizeof(LoRAExpertEntry) == 112, "LoRA expert entry layout changed");

struct LoRAExpertParams {
  uint32_t tileRows;
  uint32_t routesPerRow;
  uint32_t experts;
  uint32_t sharedSlices;
  uint32_t projection; // 0 gate, 1 up, 2 down
  uint32_t maxRank;
  uint32_t inputSize;
  uint32_t outputSize;
  uint32_t rowBegin; // source-token row range assigned to this adapter
  uint32_t rowEnd;
  uint32_t sourceInputRows; // gate/up on a Table16 tile read the original row-major tokens
};
static_assert(sizeof(LoRAExpertParams) == 44, "LoRA expert parameter layout changed");

// A mixed MoE batch binds up to one adapter per request lane. Each live tile
// launches once; its grouped route's source row chooses the adapter's table
// and rank scratch. The 4-lane bound matches SPLASH_MAXIMUM_BATCH_WIDTH.
#define LORA_EXPERT_MAX_ADAPTERS 4u
struct LoRAExpertBatchParams {
  uint32_t tileRows;
  uint32_t routesPerRow;
  uint32_t experts;
  uint32_t sharedSlices;
  uint32_t projection;
  uint32_t inputSize;
  uint32_t outputSize;
  uint32_t maxRank;
  uint32_t adapterCount;
  uint32_t sourceInputRows;
  uint32_t rowBegin[LORA_EXPERT_MAX_ADAPTERS];
  uint32_t rowEnd[LORA_EXPERT_MAX_ADAPTERS];
  uint32_t rankStride[LORA_EXPERT_MAX_ADAPTERS];
};
static_assert(sizeof(LoRAExpertBatchParams) == 88, "LoRA expert batch layout changed");

struct LoRAExpertActivationParams {
  uint32_t tileRows;
  uint32_t intermediateSize;
};
static_assert(sizeof(LoRAExpertActivationParams) == 8, "LoRA expert activation layout changed");
