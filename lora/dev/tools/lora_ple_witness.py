#!/usr/bin/env python3
"""Check a cold Flash PLE decode capture against its installed MLX table."""
import argparse
import json
import struct
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def header(path):
    with path.open('rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        return 8 + size, json.loads(f.read(size))


def read_tensor(path, base, tensor, start, size):
    first, end = tensor['data_offsets']
    require(0 <= start <= start + size <= end - first, 'tensor slice out of bounds')
    with path.open('rb') as f:
        f.seek(base + first + start)
        data = f.read(size)
    require(len(data) == size, 'short installed tensor read')
    return data


def bf16_float(bits):
    return struct.unpack('<f', struct.pack('<I', bits << 16))[0]


def bf16_bits(value):
    bits = struct.unpack('<I', struct.pack('<f', value))[0]
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) & 0xffff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('model_root', type=Path)
    parser.add_argument('binding', type=Path, help='runner binding JSON for this one request')
    args = parser.parse_args()
    cap = json.loads((args.capture / 'ple.json').read_text())
    binding = json.loads(args.binding.read_text())
    config = json.loads((args.model_root / 'config.json').read_text())
    text = config['text_config']
    require(binding['adapter_version'] and binding['adapter_path'], 'missing pinned adapter binding')
    require(binding['cold'] and binding['request_id'], 'request is not an attributed cold request')
    history, token = cap['history'], cap['token']
    sequence = binding['prompt_tokens'] + binding['output_tokens']
    pos = cap['position']
    require(cap['stage'] == 'decode' and
            cap['file_offset'] == cap['table_offset'] + cap['row'] * cap['row_bytes'],
            'not an attributed decode-stage table read')
    require(pos == len(history) and pos >= len(binding['prompt_tokens']), 'not a decode position')
    require(sequence[:pos] == history and len(sequence) > pos and sequence[pos] == token,
            'captured token/history differs from bound continuation')
    require(cap['adapter_version'] == binding['adapter_version'], 'decode used a different adapter version')
    ngram, heads_per = text['ngram_size'], text['heads_per_ngram']
    heads = (ngram - 1) * heads_per
    stem = 'language_model.model.layers.1.ple.ple_embedding.'
    base_path = args.model_root / 'target/base-00001-of-00022.safetensors'
    base, meta = header(base_path)
    def values(name, count):
        t = meta[stem + name]
        require(t['dtype'] == 'I64' and t['shape'] == [count], 'bad PLE hash metadata')
        return list(struct.unpack('<' + 'q' * count, read_tensor(base_path, base, t, 0, 8 * count)))
    multipliers = values('layer_multipliers', ngram)
    offsets = values('ngram_heads_offsets', heads)
    sizes = values('ngram_heads_vocab_sizes', heads)
    eos = text['eos_token_id']
    require(cap['ngram'] == ngram and cap['heads_per_ngram'] == heads_per and cap['eos'] == eos and
            cap['multipliers'] == multipliers and cap['offsets'] == offsets and cap['vocabularies'] == sizes,
            'runtime hash metadata differs from installed checkpoint')
    head = cap['head']
    require(0 <= head < heads and sizes[head] > 0, 'invalid head')
    context = [token]
    cut = False
    for back in range(1, ngram):
        cut = cut or pos < back or history[pos - back] == eos
        context.append(eos if cut else history[pos - back])
    gram = head // heads_per + 2
    mixed = 0
    for i in range(gram):
        mixed ^= context[i] * multipliers[i]
    row = offsets[head] + mixed % sizes[head]
    require(row == cap['row'], 'read row differs from independently computed hash')
    # The installed Flash checkpoint has 128 numbered modules concatenated by row.
    tensors = {}
    for path in sorted((args.model_root / 'target').glob('ple-*.safetensors')):
        data_start, entries = header(path)
        for key, tensor in entries.items():
            if key.startswith(stem + 'ngram_embedding.shards.'):
                tensors[key] = (path, data_start, tensor)
    shard_stem = stem + 'ngram_embedding.shards.'
    remaining = row
    shard = 0
    while True:
        module = shard_stem + str(shard)
        path, data_start, weight = tensors[module + '.weight']
        count = weight['shape'][0]
        if remaining < count:
            break
        remaining -= count
        shard += 1
    quant = config['quantization'].get(module, config['quantization'])
    require(quant['bits'] == 4 and quant['group_size'] == 32 and quant['mode'] == 'affine',
            'fixture is not MLX affine 4-bit/group-32')
    scales = tensors[module + '.scales']
    biases = tensors[module + '.biases']
    require(weight['dtype'] == 'U32' and weight['shape'][1:] == [20] and
            scales[2]['dtype'] == biases[2]['dtype'] == 'BF16' and
            scales[2]['shape'] == biases[2]['shape'] == [count, 5], 'unexpected Flash PLE geometry')

    def decode(local_row):
        codes = read_tensor(path, data_start, weight, local_row * 80, 80)
        s = read_tensor(*scales, local_row * 10, 10)
        z = read_tensor(*biases, local_row * 10, 10)
        result = bytearray()
        installed = bytearray()
        for group in range(5):
            sb = struct.unpack_from('<H', s, group * 2)[0]
            zb = struct.unpack_from('<H', z, group * 2)[0]
            block = codes[group * 16:(group + 1) * 16]
            installed.extend(struct.pack('<HH', sb, zb) + block)
            for byte in block:
                for code in (byte & 15, byte >> 4):
                    result.extend(struct.pack('<H', bf16_bits(code * bf16_float(sb) + bf16_float(zb))))
        return result, installed
    expected, installed = decode(remaining)
    require(cap['width'] == len(expected) // 2 and count > 1, 'unexpected captured head width')
    other, _ = decode(remaining - 1 if remaining else 1)
    require(expected != other, 'installed adjacent row is indistinguishable')
    require(cap['row_bytes'] == len(installed) and (args.capture / 'ple.row').read_bytes() == installed,
            'native file read does not match the installed logical row')
    actual = (args.capture / 'ple.head.bf16').read_bytes()
    require(actual == expected, 'post-gather BF16 head differs from independently decoded installed row')
    print(json.dumps({'result': 'pass', 'adapter_version': binding['adapter_version'],
                      'request_id': binding['request_id'], 'position': pos, 'token': token,
                      'head': head, 'logical_row': row, 'installed_shard': shard,
                      'installed_row': remaining, 'bf16_elements': len(expected) // 2}))


if __name__ == '__main__':
    main()
