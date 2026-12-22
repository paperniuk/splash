#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "model/GgufFile.hpp"

#include <array>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
namespace gguf = splash::test::gguf;
using splash::test::require;
using splash::model::ggml::kF32;

constexpr uint32_t kQ4_K = 12;
static_assert(std::string_view(splash::model::ggmlTypeTraits(kQ4_K)->name) == "Q4_K");
constexpr uint64_t kQ4KBlockBytes = 144;

// A file of one tensor, "weight", with one Q4_K block of data.
gguf::Bytes model(const std::vector<uint64_t> &dims, uint64_t displacement = 0, uint32_t type = kQ4_K) {
  return gguf::file({}, {{"weight", dims, type, gguf::Bytes(kQ4KBlockBytes), displacement}});
}

// A file whose only key, "unused", is an array: its element type and count,
// then the encoded elements.
gguf::Bytes array(const gguf::Bytes &value) { return gguf::file({{"unused", gguf::kArray, value}}, {}); }

// An array that declares count uint64 elements and holds none.
gguf::Bytes emptyUint64Array(uint64_t count) {
  gguf::Bytes value;
  gguf::append(value, gguf::kUint64);
  gguf::append(value, count);
  return array(value);
}

// An F32 tensor of `count` values whose every byte is `fill`, which tells its
// bytes from another tensor's.
gguf::Tensor filled(std::string name, uint64_t count, uint8_t fill) {
  return {std::move(name), {count}, kF32, gguf::Bytes(count * sizeof(float), fill)};
}

// A part of a split GGUF: the keys, the split keys written into
// every part, and the part's tensors.
gguf::Bytes part(std::vector<gguf::Key> keys, uint16_t number, uint16_t count, int32_t tensors,
                 const std::vector<gguf::Tensor> &held) {
  for (gguf::Key &key : gguf::splitKeys(number, count, tensors)) keys.push_back(std::move(key));
  return gguf::file(keys, held);
}

// A GGUF split in two as GGUF's split files store it, tensors in both
// parts, the metadata in the first: each tensor is read from its part, at
// its offset in that part's data, which starts after that part's header.
// Parts out of split order, a tensor in both parts and a split.tensors.count
// the parts do not hold are refused.
void checkSplit(const std::filesystem::path &directory) {
  const std::vector<gguf::Tensor> first{filled("a", 8, 0xa1), filled("b", 16, 0xb2)},
      second{filled("c", 8, 0xc3), filled("d", 24, 0xd4)};
  const std::vector<std::filesystem::path> paths{directory / "split-00001-of-00002.gguf",
                                                 directory / "split-00002-of-00002.gguf"};
  const auto write = [&](int32_t tensors, const std::vector<gguf::Tensor> &later) {
    splash::test::writeFile(paths[0], part({gguf::stringKey("general.architecture", "fixture")}, 0, 2, tensors, first));
    splash::test::writeFile(paths[1], part({}, 1, 2, tensors, later));
  };
  write(4, second);
  {
    const splash::model::OpenGguf split(paths);
    const splash::model::GgufFile &file = split.file();
    require(file.tensors().size() == 4 && file.tensors().back().file == 1 &&
                file.metadata().architecture() == "fixture" && file.metadata().unsignedValue("split.count") == 2,
            "a split GGUF's tensors and its first part's metadata changed");
    // The parts' headers differ in size, so a tensor read at the other
    // part's data offset reads other bytes.
    require(file.source(0).dataOffset() != file.source(1).dataOffset(), "the split parts' data offsets are the same");
    require(file.require("c").offset == 0 && file.require("d").offset == second[0].data.size(),
            "a split part's tensor offsets are not in its own data");
    for (uint32_t number = 0; number < 2; ++number)
      for (const gguf::Tensor &expected : number ? second : first) {
        const splash::model::GgufTensor &tensor = file.require(expected.name);
        gguf::Bytes read(tensor.bytes);
        file.source(tensor.file).readData(tensor.offset, read);
        require(tensor.file == number && read == expected.data,
                "split GGUF tensor " + expected.name + " is not read from its part");
      }
  }
  splash::test::rejects([&] { splash::model::OpenGguf reversed({paths[1], paths[0]}); },
                        "GGUF split file " + paths[0].string() + " is out of order",
                        "accepted a split GGUF's parts out of order");
  write(3, {first[0]});
  splash::test::rejects([&] { splash::model::OpenGguf split(paths); }, "duplicate GGUF tensor: a",
                        "accepted a tensor in two split parts");
  write(5, second);
  splash::test::rejects([&] { splash::model::OpenGguf split(paths); },
                        "the GGUF's split files hold another number of tensors than split.tensors.count",
                        "accepted a split.tensors.count the parts do not hold");
}

// A split GGUF whose first part holds the metadata alone and ends at its
// header, unpadded (its data section is empty), and whose tensors are in the
// parts after it.
void checkMetadataPart(const std::filesystem::path &directory) {
  const std::vector<gguf::Tensor> tensors{filled("a", 8, 0xa1), filled("b", 16, 0xb2)};
  const std::vector<std::filesystem::path> paths{directory / "metadata-00001-of-00002.gguf",
                                                 directory / "metadata-00002-of-00002.gguf"};
  // An architecture name of the length that leaves the header unaligned.
  std::string architecture = "fixture";
  gguf::Bytes first = part({gguf::stringKey("general.architecture", architecture)}, 0, 2, 2, {});
  if (first.size() % gguf::kAlignment == 0)
    first = part({gguf::stringKey("general.architecture", architecture += "s")}, 0, 2, 2, {});
  splash::test::writeFile(paths[0], first);
  splash::test::writeFile(paths[1], part({}, 1, 2, 2, tensors));
  const splash::model::OpenGguf split(paths);
  const splash::model::GgufFile &file = split.file();
  require(file.tensors().size() == 2 && file.tensors().front().file == 1 &&
              file.metadata().architecture() == architecture && file.source(0).dataOffset() == first.size(),
          "a split GGUF's metadata-only first part was not read as an empty data section");
  for (const gguf::Tensor &expected : tensors) {
    const splash::model::GgufTensor &tensor = file.require(expected.name);
    gguf::Bytes read(tensor.bytes);
    file.source(tensor.file).readData(tensor.offset, read);
    require(tensor.file == 1 && read == expected.data,
            "split GGUF tensor " + expected.name + " is not read from the part after the metadata");
  }
}

// A key of `type` whose encoded value is `value`'s bytes.
template <class T> gguf::Key typedKey(std::string name, uint32_t type, T value) {
  gguf::Key key{std::move(name), type, {}};
  gguf::append(key.value, value);
  return key;
}

// The split.* keys of the first file, as GgufFile holds them to the files
// read: gguf-split --merge's one file (split.count 0, its first part's
// split.no and split.tensors.count kept), as llama.cpp's loader reads it, of
// its whole contents and of its header alone; an ordinary file, of
// split.count 1 or of none; a part whose split.count names files not read; a
// first file of another split.no; a split.tensors.count of another number;
// split.count 0 of two files or without split.no or split.tensors.count; and
// split.* of a type other than a whole number's, negative ones included.
void checkSplitMetadata(const std::filesystem::path &directory) {
  const std::vector<gguf::Tensor> tensors{filled("a", 8, 0xa1), filled("b", 16, 0xb2)};
  const auto path = directory / "merged.gguf", second = directory / "merged-second.gguf";
  const gguf::Key architecture = gguf::stringKey("general.architecture", "fixture");
  const auto opened = [&](const std::vector<gguf::Key> &keys, splash::model::SourceContents contents) {
    splash::test::writeFile(path, gguf::file(keys, tensors));
    splash::model::WeightSource source(path);
    const std::array<splash::model::WeightSource *, 1> sources{&source};
    const splash::model::GgufFile file(sources, contents, true);
    return file.tensors().size();
  };
  const auto accepts = [&](const std::vector<gguf::Key> &keys, const std::string &what) {
    for (const auto contents : {splash::model::SourceContents::Files, splash::model::SourceContents::Headers})
      require(opened(keys, contents) == tensors.size(),
              what + (contents == splash::model::SourceContents::Files ? "" : ", header alone") + " was not read");
  };
  const auto refuses = [&](const std::vector<gguf::Key> &keys, std::string_view expected, const std::string &what) {
    for (const auto contents : {splash::model::SourceContents::Files, splash::model::SourceContents::Headers})
      splash::test::rejects([&] { (void)opened(keys, contents); }, expected,
                            "accepted " + what +
                                (contents == splash::model::SourceContents::Files ? "" : ", header alone"));
  };
  const auto keysWith = [&](std::vector<gguf::Key> split) {
    split.insert(split.begin(), architecture);
    return split;
  };
  // gguf-split --merge: split.count 0 (uint16), split.no 0 (uint16), split.tensors.count (int32).
  accepts(keysWith(gguf::splitKeys(0, 0, 2)), "a merged GGUF of split.count 0");
  {
    splash::test::writeFile(path, gguf::file(keysWith(gguf::splitKeys(0, 0, 2)), tensors));
    const splash::model::OpenGguf merged({path}, splash::model::SourceContents::Files, true);
    const splash::model::GgufFile &file = merged.file();
    for (const gguf::Tensor &expected : tensors) {
      const splash::model::GgufTensor &tensor = file.require(expected.name);
      gguf::Bytes read(tensor.bytes);
      file.source(tensor.file).readData(tensor.offset, read);
      require(tensor.file == 0 && read == expected.data, "a merged GGUF's tensor " + expected.name + " was misread");
    }
    require(file.metadata().contains("split.count") && file.metadata().integerValue("split.count") == 0 &&
                file.metadata().types.at("split.count") == gguf::kUint16,
            "a merged GGUF's split.count was not kept as a uint16 0");
  }
  accepts({architecture}, "a GGUF of no split.*");
  accepts(keysWith(gguf::splitKeys(0, 1, 2)), "a GGUF of split.count 1");
  // Any whole-number type: uint32 and uint64 counts, an int32 split.no.
  accepts(keysWith({gguf::uint32Key("split.count", 0), typedKey<int32_t>("split.no", gguf::kInt32, 0),
                    typedKey<uint64_t>("split.tensors.count", gguf::kUint64, 2)}),
          "a merged GGUF of other whole-number types");

  const std::string_view merged = "a merged GGUF (split.count 0) is one file that states its split.no and "
                                  "split.tensors.count";
  refuses(keysWith(gguf::splitKeys(0, 2, 2)), "the GGUF's split.count does not match its 1 file",
          "the first part of two read alone");
  refuses(keysWith(gguf::splitKeys(1, 2, 2)), "the GGUF's first file is split part 1, not the first",
          "a second part read as the first");
  refuses(keysWith(gguf::splitKeys(1, 0, 2)), "the GGUF's first file is split part 1, not the first",
          "a merged GGUF of split.no 1");
  refuses(keysWith(gguf::splitKeys(0, 0, 3)),
          "the GGUF's split files hold another number of tensors than split.tensors.count",
          "a merged GGUF of another split.tensors.count");
  refuses(keysWith(gguf::splitKeys(0, 1, 1)),
          "the GGUF's split files hold another number of tensors than split.tensors.count",
          "a GGUF of split.count 1 and another split.tensors.count");
  refuses(keysWith({gguf::splitKeys(0, 0, 2)[1], gguf::splitKeys(0, 0, 2)[2]}), merged,
          "a merged GGUF without split.no");
  refuses(keysWith({gguf::splitKeys(0, 0, 2)[0], gguf::splitKeys(0, 0, 2)[1]}), merged,
          "a merged GGUF without split.tensors.count");
  refuses(keysWith({gguf::stringKey("split.count", "0")}), "invalid split.count: not a whole number",
          "a string split.count");
  refuses(keysWith({gguf::float32Key("split.count", 1.0F)}), "invalid split.count: not a whole number",
          "a float split.count");
  refuses(keysWith({gguf::boolKey("split.count", true)}), "invalid split.count: not a whole number",
          "a bool split.count");
  refuses(keysWith({gguf::int32ArrayKey("split.count", {1})}), "invalid split.count: not a whole number",
          "an array split.count");
  refuses(keysWith({typedKey<int16_t>("split.count", 3 /* int16 */, -1)}), "invalid split.count: not a whole number",
          "a negative split.count");
  refuses(keysWith({gguf::splitKeys(0, 0, 2)[1], typedKey<int32_t>("split.no", gguf::kInt32, -1),
                    gguf::splitKeys(0, 0, 2)[2]}),
          "invalid split.no: not a whole number", "a negative split.no");
  refuses(keysWith({gguf::splitKeys(0, 0, 2)[0], gguf::splitKeys(0, 0, 2)[1],
                    typedKey<int32_t>("split.tensors.count", gguf::kInt32, -2)}),
          "invalid split.tensors.count: not a whole number", "a negative split.tensors.count");
  refuses(keysWith({gguf::splitKeys(0, 0, 2)[0], gguf::splitKeys(0, 0, 2)[1],
                    gguf::stringKey("split.tensors.count", "2")}),
          "invalid split.tensors.count: not a whole number", "a string split.tensors.count");

  // split.count 0 of two files: each is a part, neither a merged GGUF.
  splash::test::writeFile(path, part({architecture}, 0, 0, 4, tensors));
  splash::test::writeFile(second, part({}, 1, 0, 4, {filled("c", 8, 0xc3), filled("d", 8, 0xd4)}));
  splash::test::rejects([&] { splash::model::OpenGguf split({path, second}, splash::model::SourceContents::Files, true); }, merged,
                        "accepted split.count 0 of two files");
}
} // namespace

int main() {
  try {
    const splash::test::TemporaryDirectory directory("splash-gguf-file");
    const auto path = directory.path() / "test.gguf";
    // Parsing data must fail with the expected error.
    const auto rejects = [&](const char *name, const gguf::Bytes &data, std::string_view expected) {
      splash::test::writeFile(path, data);
      splash::test::rejects([&] {
        splash::model::WeightSource source(path);
        splash::model::GgufFile file(source);
      }, expected, std::string("accepted invalid GGUF: ") + name);
    };
    splash::test::writeFile(path, gguf::file({gguf::stringKey("general.architecture", "fixture"),
                                              gguf::uint32Key("fixture.block_count", 2)},
                                             {{"weight", {256, 1}, kQ4_K, gguf::Bytes(kQ4KBlockBytes)}}));
    splash::model::WeightSource source(path);
    splash::model::GgufFile valid(source);
    const splash::model::GgufMetadata &metadata = valid.metadata();
    require(metadata.architecture() == "fixture" && metadata.unsignedValue("fixture.block_count") == 2,
            "metadata values changed");
    const auto &weight = valid.require("weight");
    require(weight.bytes == kQ4KBlockBytes && weight.elements() == 256 && weight.rows() == 1,
            "valid Q4_K shape/size changed");
    require(source.dataOffset() + weight.offset + weight.bytes == source.bytes(),
            "valid data must end exactly at EOF");

    constexpr std::string_view overflow = "GGUF size overflows", pastEnd = "runs past the end of the file";
    rejects("shape overflow", model({256, uint64_t{1} << 60}), overflow);
    rejects("row product overflow", model({256, uint64_t{1} << 63, 2}), overflow);
    rejects("byte size overflow", model({uint64_t{1} << 62}, 0, kF32), overflow);
    rejects("offset addition overflow", model({256, 1}, std::numeric_limits<uint64_t>::max() - 31), pastEnd);
    rejects("offset past EOF", model({256, 1}, 160), pastEnd);
    rejects("zero dimension", model({256, 0}), "zero tensor dimension");
    rejects("unaligned block", model({255, 1}), "not block aligned");
    rejects("unaligned offset", model({256, 1}, 1), "tensor data is misaligned");
    auto truncated = model({256, 1});
    truncated.pop_back();
    rejects("truncated tensor", truncated, pastEnd);
    const gguf::Tensor block{"weight", {256, 1}, kQ4_K, gguf::Bytes(kQ4KBlockBytes)};
    rejects("duplicate name", gguf::file({}, {block, block}), "duplicate GGUF tensor: weight");
    rejects("alignment under 8", gguf::file({gguf::uint32Key("general.alignment", 4)}, {block}),
            "invalid GGUF alignment");
    // The first part of a split GGUF read alone, whose split.count names the
    // others.
    rejects("lone split part", gguf::file({gguf::uint32Key("split.count", 3)}, {block}),
            "the GGUF's split.count does not match its 1 file");
    // Whatever the types of the two values, and for an array too.
    rejects("duplicate key",
            gguf::file({gguf::uint32Key("fixture.block_count", 2), gguf::stringKey("fixture.block_count", "2")}, {}),
            "duplicate GGUF metadata key: fixture.block_count");
    rejects("duplicate array key",
            gguf::file({gguf::int32ArrayKey("fixture.widths", {1}), gguf::int32ArrayKey("fixture.widths", {2})}, {}),
            "duplicate GGUF metadata key: fixture.widths");
    rejects("overflowing array size", emptyUint64Array(uint64_t{1} << 62), overflow);
    rejects("truncated array", emptyUint64Array(100), "GGUF header is truncated");
    gguf::Bytes nested;
    for (int i = 0; i < 18; ++i) {
      gguf::append(nested, gguf::kArray);
      gguf::append<uint64_t>(nested, 1);
    }
    rejects("excessive nesting", array(nested), "nesting is too deep");
    checkSplit(directory.path());
    checkMetadataPart(directory.path());
    checkSplitMetadata(directory.path());
    std::cout << "GGUF parser bounds tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
