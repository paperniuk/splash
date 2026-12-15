#include "qwen4_cpu_oracle.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace splash::model {
namespace {
const char *required(const char *name) {
  const char *value = std::getenv(name);
  if (!value || !*value) throw std::runtime_error(std::string("missing ") + name);
  return value;
}

class ReferenceProcess {
public:
  ReferenceProcess() {
    const std::string python = required("SPLASH_TEST_CPU_ORACLE_PYTHON");
    const std::string script = required("SPLASH_TEST_CPU_ORACLE_SCRIPT");
    const std::string adapter = required("SPLASH_TEST_CPU_ORACLE_ADAPTER");
    coverage_ = required("SPLASH_TEST_CPU_ORACLE_COVERAGE");
    char temp[] = "/tmp/splash-cpu-oracle-XXXXXX";
    if (!mkdtemp(temp)) throw std::runtime_error("cannot create CPU oracle staging directory");
    directory_ = temp;
    inputPath_ = directory_ + "/input";
    outputPath_ = directory_ + "/output";
    rowIdsPath_ = directory_ + "/row_ids";
    int toChild[2], fromChild[2];
    if (pipe(toChild) || pipe(fromChild)) throw std::runtime_error("cannot create CPU oracle pipes");
    pid_ = fork();
    if (pid_ < 0) throw std::runtime_error("cannot fork CPU oracle");
    if (!pid_) {
      dup2(toChild[0], STDIN_FILENO);
      dup2(fromChild[1], STDOUT_FILENO);
      close(toChild[0]); close(toChild[1]); close(fromChild[0]); close(fromChild[1]);
      execl(python.c_str(), python.c_str(), script.c_str(), "--adapter", adapter.c_str(), nullptr);
      _exit(127);
    }
    close(toChild[0]); close(fromChild[1]);
    input_ = fdopen(toChild[1], "w");
    output_ = fdopen(fromChild[0], "r");
    if (!input_ || !output_) throw std::runtime_error("cannot open CPU oracle pipes");
    if (fputs("{\"command\":\"inventory\"}\n", input_) < 0 || fflush(input_))
      throw std::runtime_error("cannot request CPU oracle inventory");
    const std::string inventory = readReply();
    if (inventory.find("\"targets\"") == std::string::npos ||
        inventory.find("\"error\"") != std::string::npos)
      throw std::runtime_error("invalid CPU oracle inventory: " + inventory);
    const std::regex target(R"re(\{\s*"layer"\s*:\s*(\d+)\s*,\s*"projection"\s*:\s*"([^"]+)"\s*\})re");
    for (std::sregex_iterator it(inventory.begin(), inventory.end(), target), end; it != end; ++it)
      targets_.emplace(static_cast<uint32_t>(std::stoul((*it)[1].str())), (*it)[2].str());
  }
  ~ReferenceProcess() {
    if (input_) fclose(input_);
    if (output_) fclose(output_);
    if (pid_ > 0) { int status; waitpid(pid_, &status, 0); }
    std::error_code ignored;
    std::filesystem::remove_all(directory_, ignored);
  }
  bool has(uint32_t layer, const char *projection) const { return targets_.contains({layer, projection}); }
  void apply(uint32_t layer, const char *projection, const uint16_t *input, void *output,
             uint32_t rows, uint32_t inputSize, uint32_t outputSize, uint32_t outputStride,
             uint32_t outputOffset, bool floatOutput = false, const uint32_t *rowIds = nullptr) {
    std::lock_guard lock(mutex_);
    const size_t inputBytes = size_t(rows) * inputSize * sizeof(uint16_t);
    const size_t outputBytes = size_t(rows) * outputStride * (floatOutput ? sizeof(float) : sizeof(uint16_t));
    writeFile(inputPath_, input, inputBytes);
    writeFile(outputPath_, output, outputBytes);
    if (rowIds) writeFile(rowIdsPath_, rowIds, size_t(rows) * sizeof(uint32_t));
    if (fprintf(input_, "{\"layer\":%u,\"projection\":\"%s\",\"rows\":%u,"
                        "\"input_size\":%u,\"output_size\":%u,\"output_stride\":%u,"
                        "\"output_offset\":%u,\"input_file\":\"%s\",\"output_file\":\"%s\","
                        "\"output_dtype\":\"%s\"%s%s%s}\n",
                layer, projection, rows, inputSize, outputSize, outputStride, outputOffset,
                inputPath_.c_str(), outputPath_.c_str(), floatOutput ? "F32" : "BF16",
                rowIds ? ",\"row_ids_file\":\"" : "", rowIds ? rowIdsPath_.c_str() : "",
                rowIds ? "\"" : "") < 0 || fflush(input_))
      throw std::runtime_error("cannot send CPU oracle request");
    const std::string reply = readReply();
    if (reply.find("\"error\"") != std::string::npos || reply.find("\"applied\"") == std::string::npos)
      throw std::runtime_error("CPU oracle rejected projection: " + reply);
    std::ifstream file(outputPath_, std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(output), static_cast<std::streamsize>(outputBytes)) ||
        file.peek() != std::char_traits<char>::eof())
      throw std::runtime_error("invalid CPU oracle output");
    if (fputs("{\"command\":\"coverage\"}\n", input_) < 0 || fflush(input_))
      throw std::runtime_error("cannot request CPU oracle coverage");
    const std::string coverage = readReply();
    if (coverage.find("\"targets\"") == std::string::npos)
      throw std::runtime_error("invalid CPU oracle coverage: " + coverage);
    writeFile(coverage_, coverage.data(), coverage.size());
  }
private:
  static void writeFile(const std::string &path, const void *data, size_t size) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
    file.close();
    if (!file) throw std::runtime_error("cannot write CPU oracle staging file: " + path);
  }
  std::string readReply() {
    char *line = nullptr;
    size_t length = 0;
    const ssize_t count = getline(&line, &length, output_);
    if (count < 0) { free(line); throw std::runtime_error("CPU oracle exited without a reply"); }
    std::string reply(line, static_cast<size_t>(count));
    free(line);
    return reply;
  }
  std::mutex mutex_;
  std::string directory_, inputPath_, outputPath_, rowIdsPath_, coverage_;
  std::set<std::pair<uint32_t, std::string>> targets_;
  pid_t pid_ = -1;
  FILE *input_ = nullptr, *output_ = nullptr;
};
} // namespace
namespace {
ReferenceProcess &referenceProcess() {
  static ReferenceProcess process;
  return process;
}
}

bool referenceEnabled() {
  const char *marker = std::getenv("SPLASH_TEST_CPU_ORACLE_MARKER");
  return marker && *marker && std::filesystem::exists(marker);
}

bool referenceAttentionHasOutput(uint32_t layer) {
  return referenceProcess().has(layer, "o_proj");
}

bool referenceHasProjection(uint32_t layer, const char *projection) {
  return referenceProcess().has(layer, projection);
}

void referenceUpdateTiled(uint32_t layer, const char *projection, uint16_t *input, uint16_t *output,
                          uint32_t rows, uint32_t inputSize, uint32_t outputSize,
                          uint32_t headDimension, uint32_t keyHeads, uint32_t valueHeads) {
  std::vector<uint16_t> logical(size_t(rows) * inputSize);
  const uint32_t headsPerKey = valueHeads / keyHeads;
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t head = 0; head < valueHeads; ++head) {
      const uint32_t physical = (head % headsPerKey) * keyHeads + head / headsPerKey;
      std::memcpy(logical.data() + size_t(row) * inputSize + head * headDimension,
                  input + size_t(row) * inputSize + physical * headDimension,
                  headDimension * sizeof(uint16_t));
    }
  referenceProcess().apply(layer, projection, logical.data(), output, rows, inputSize, outputSize, outputSize, 0);
}


void referenceAttentionUpdate(uint32_t layer, const char *projection, uint16_t *input,
                              uint16_t *output, uint32_t rows, uint32_t inputSize,
                              uint32_t outputSize, uint32_t outputStride, uint32_t outputOffset) {
  referenceProcess().apply(layer, projection, input, output, rows, inputSize, outputSize, outputStride, outputOffset);
}

void referenceExpertUpdate(uint32_t layer, const char *projection, const uint16_t *input,
                           float *output, uint32_t rows, uint32_t inputSize, uint32_t outputSize,
                           const uint32_t *rowIds) {
  referenceProcess().apply(layer, projection, input, output, rows, inputSize, outputSize, outputSize, 0, true, rowIds);
}
} // namespace splash::model
