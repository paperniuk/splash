#include "model/PeftAdapter.hpp"
#include "model/Qwen3_6Moe.hpp"
#include "model/Qwen3_8.hpp"
#include "model/Qwen4Exp.hpp"

#include <exception>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <string_view>

int main(int argc, char **argv) {
  if (argc < 4 || argc > 5 || (std::string_view(argv[1]) != "27b" && std::string_view(argv[1]) != "35b" &&
                                   std::string_view(argv[1]) != "flash-next") ||
      (argc == 5 && std::string_view(argv[4]) != "--details" &&
       std::string_view(argv[4]) != "--factor-hex")) {
    std::cerr << "usage: peft-inspect 27b|35b|flash-next ADAPTER_DIRECTORY BASE_FINGERPRINT [--details|--factor-hex]\n";
    return 2;
  }
  try {
    const splash::model::Qwen3_8Layout dense;
    const splash::model::Qwen3_6MoeLayout moe;
    const splash::model::Qwen4ExpLayout flash;
    const splash::model::QwenTargetDimensions &dimensions =
        std::string_view(argv[1]) == "27b" ? static_cast<const splash::model::QwenTargetDimensions &>(dense)
        : std::string_view(argv[1]) == "35b" ? static_cast<const splash::model::QwenTargetDimensions &>(moe)
                                             : static_cast<const splash::model::QwenTargetDimensions &>(flash);
    splash::model::PeftAdapter adapter(argv[2], dimensions, argv[3]);
    size_t savedTensors = 0;
    for (const auto &pair : adapter.pairs())
      savedTensors += 2 + static_cast<bool>(pair.loraBias) + static_cast<bool>(pair.baseBias) +
                      static_cast<bool>(pair.magnitude);
    std::cout << "version " << adapter.versionId() << "\n"
              << "pairs " << adapter.pairs().size() << "\n"
              << "tensors " << savedTensors << "\n"
              << "weight_bytes " << adapter.weightBytes() << "\n"
              << "resident_admission_bytes " << adapter.estimatedResidentBytes() << "\n";
    if (argc == 5 && std::string_view(argv[4]) == "--factor-hex") {
      const auto &pair = adapter.pairs().front();
      for (const auto *tensor : {pair.a, pair.b}) {
        const bool transpose = tensor == pair.a ? pair.transposeA : pair.transposeB;
        std::vector<uint8_t> materialized(splash::model::adapterFactorBytes(*tensor));
        splash::model::readAdapterFactor(*tensor, transpose, materialized);
        std::cout << (tensor == pair.a ? "a_hex " : "b_hex ");
        for (size_t i = 0; i < std::min<size_t>(materialized.size(), 64); ++i)
          std::cout << std::hex << std::setw(2) << std::setfill('0') << unsigned(materialized[i]);
        std::cout << std::dec << '\n';
      }
    }
    if (argc == 5 && std::string_view(argv[4]) == "--details")
      for (const auto &pair : adapter.pairs())
        std::cout << pair.module << " rank=" << pair.rank << " input=" << pair.input
                  << " output=" << pair.output << " scale=" << pair.scale
                  << " expert=" << pair.key.expert
                  << (pair.loraBias ? " lora_bias" : "")
                  << (pair.baseBias ? " base_bias" : "")
                  << (pair.magnitude ? " dora" : "") << "\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
