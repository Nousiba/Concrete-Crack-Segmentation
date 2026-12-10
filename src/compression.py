"""Lossless compression of the binary crack masks.

Bonus work for CSE281: the final output of the frozen pipeline is a binary
mask, so two lossless codecs are implemented here and measured on the same
held-out test predictions.

* Run-length encoding: one unsigned varint per run of equal pixels, in
  row-major order, after a header holding the width, height and the value of
  the first pixel.
* Huffman coding: the same run lengths, entropy coded with a canonical
  Huffman code, with the codebook carried in the header.

Both encoders are verified lossless by decoding and comparing with the input
in src/compression_cli.py and in tests/test_compression.py.
"""
from heapq import heapify, heappop, heappush

import numpy as np

UINT8_BITS_PER_PIXEL = 8
PACKED_BITS_PER_PIXEL = 1


def _as_binary(mask):
    """Return a 2-D 0/1 uint8 copy of a mask, rejecting empty or 3-D input."""
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    if array.size == 0:
        raise ValueError("mask must not be empty")
    return (array > 0).astype(np.uint8)


def _runs(mask):
    """Row-major runs of a binary mask.

    Takes a 2-D mask of any numeric type. Returns a tuple
    (height, width, first_value, run_lengths) where run_lengths is a uint32
    array of the consecutive run lengths covering the whole image.
    """
    binary = _as_binary(mask)
    flat = binary.ravel()
    height, width = binary.shape
    changes = np.flatnonzero(np.diff(flat)) + 1
    starts = np.concatenate(([0], changes))
    lengths = np.diff(np.concatenate((starts, [flat.size])))
    return height, width, int(flat[0]), lengths.astype(np.int64)


def _write_varint(value, out):
    """Append an unsigned LEB128 varint to a bytearray."""
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


def _read_varint(data, position):
    """Read an unsigned LEB128 varint; returns (value, next_position)."""
    value = 0
    shift = 0
    while True:
        byte = data[position]
        position += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, position
        shift += 7


def rle_encode(mask):
    """Run-length encode a binary mask and return the encoded bytes.

    Takes a 2-D mask of any numeric type. The payload is one varint per run of
    equal pixels in row-major order; the header holds the width, the height and
    the value of the first pixel. Decode with rle_decode.
    """
    height, width, first, lengths = _runs(mask)
    out = bytearray()
    for value in (width, height, first):
        _write_varint(value, out)
    for length in lengths:
        _write_varint(int(length), out)
    return bytes(out)


def rle_decode(data):
    """Decode bytes produced by rle_encode back into a 0/1 uint8 mask."""
    width, position = _read_varint(data, 0)
    height, position = _read_varint(data, position)
    first, position = _read_varint(data, position)
    total = width * height
    flat = np.empty(total, np.uint8)
    value = first
    filled = 0
    while filled < total:
        if position >= len(data):
            raise ValueError("truncated run-length payload")
        length, position = _read_varint(data, position)
        flat[filled:filled + length] = value
        filled += length
        value ^= 1
    if filled != total:
        raise ValueError("run lengths do not cover the image")
    return flat.reshape(height, width)


def _huffman_lengths(frequencies):
    """Huffman code length per symbol for a symbol-to-count mapping."""
    symbols = sorted(frequencies)
    if len(symbols) == 1:
        return {symbols[0]: 1}
    heap = [(frequencies[s], index, (s,))
            for index, s in enumerate(symbols)]
    heapify(heap)
    lengths = {symbol: 0 for symbol in symbols}
    counter = len(heap)
    while len(heap) > 1:
        first_frequency, _, first_group = heappop(heap)
        second_frequency, _, second_group = heappop(heap)
        for symbol in first_group + second_group:
            lengths[symbol] += 1
        heappush(heap, (first_frequency + second_frequency, counter,
                        first_group + second_group))
        counter += 1
    return lengths


def _canonical_codes(lengths):
    """Canonical Huffman code per symbol as a mapping to (code, bit_length)."""
    ordered = sorted(lengths.items(), key=lambda item: (item[1], item[0]))
    codes = {}
    code = 0
    previous_length = 0
    for symbol, length in ordered:
        code <<= length - previous_length
        codes[symbol] = (code, length)
        code += 1
        previous_length = length
    return codes


class _BitWriter:
    """Accumulate bits most significant first and finish on a byte boundary."""

    def __init__(self):
        self.buffer = bytearray()
        self.current = 0
        self.count = 0

    def write(self, value, length):
        for shift in range(length - 1, -1, -1):
            self.current = (self.current << 1) | ((value >> shift) & 1)
            self.count += 1
            if self.count == 8:
                self.buffer.append(self.current)
                self.current = 0
                self.count = 0

    def finish(self):
        if self.count:
            self.buffer.append(self.current << (8 - self.count))
            self.current = 0
            self.count = 0
        return bytes(self.buffer)


class _BitReader:
    """Read bits most significant first from a bytes object."""

    def __init__(self, data):
        self.data = data
        self.position = 0
        self.current = 0
        self.count = 0

    def read_bit(self):
        if self.count == 0:
            if self.position >= len(self.data):
                raise ValueError("truncated Huffman payload")
            self.current = self.data[self.position]
            self.position += 1
            self.count = 8
        self.count -= 1
        return (self.current >> self.count) & 1


def huffman_encode(mask):
    """Huffman code the run lengths of a binary mask and return the bytes.

    Takes a 2-D mask of any numeric type. The header carries the width, the
    height, the first pixel value, the number of runs, the codebook size and
    the codebook itself as (symbol, code length) varint pairs; the payload is
    the concatenated canonical codes of the run lengths. Decode with
    huffman_decode.
    """
    height, width, first, lengths = _runs(mask)
    values, counts = np.unique(lengths, return_counts=True)
    frequencies = {int(v): int(c) for v, c in zip(values, counts)}
    codes = _canonical_codes(_huffman_lengths(frequencies))

    out = bytearray()
    for value in (width, height, first, len(lengths), len(codes)):
        _write_varint(value, out)
    for symbol in sorted(codes, key=lambda s: (codes[s][1], s)):
        _write_varint(symbol, out)
        _write_varint(codes[symbol][1], out)

    writer = _BitWriter()
    for length in lengths:
        code, bit_length = codes[int(length)]
        writer.write(code, bit_length)
    return bytes(out) + writer.finish()


def huffman_decode(data):
    """Decode bytes produced by huffman_encode back into a 0/1 uint8 mask."""
    position = 0
    header = []
    for _ in range(5):
        value, position = _read_varint(data, position)
        header.append(value)
    width, height, first, run_count, codebook_size = header

    lengths = {}
    for _ in range(codebook_size):
        symbol, position = _read_varint(data, position)
        bit_length, position = _read_varint(data, position)
        lengths[symbol] = bit_length
    codes = _canonical_codes(lengths)
    lookup = {(code, bit_length): symbol
              for symbol, (code, bit_length) in codes.items()}

    reader = _BitReader(data[position:])
    run_lengths = np.empty(run_count, np.int64)
    for index in range(run_count):
        code = 0
        bit_length = 0
        while (code, bit_length) not in lookup:
            code = (code << 1) | reader.read_bit()
            bit_length += 1
            if bit_length > 64:
                raise ValueError("no Huffman code matched the payload")
        run_lengths[index] = lookup[(code, bit_length)]

    total = width * height
    if int(run_lengths.sum()) != total:
        raise ValueError("run lengths do not cover the image")
    flat = np.empty(total, np.uint8)
    value = first
    filled = 0
    for length in run_lengths:
        flat[filled:filled + length] = value
        filled += length
        value ^= 1
    return flat.reshape(height, width)


def measure(mask):
    """Compressed sizes in bits for one mask.

    Takes a 2-D binary mask. Returns a dict with the pixel count, the size of
    the same mask stored as uint8, bit-packed at one bit per pixel, and with
    each codec, plus the ratio of each codec against the two raw baselines.
    """
    binary = _as_binary(mask)
    pixels = int(binary.size)
    packed_bytes = int(np.packbits(binary.ravel()).size)
    rle_bytes = len(rle_encode(binary))
    huffman_bytes = len(huffman_encode(binary))
    return {
        "pixels": pixels,
        "crack_pixels": int(binary.sum()),
        "uint8_bytes": pixels,
        "packed_bytes": packed_bytes,
        "rle_bytes": rle_bytes,
        "huffman_bytes": huffman_bytes,
        "rle_bits_per_pixel": 8.0 * rle_bytes / pixels,
        "huffman_bits_per_pixel": 8.0 * huffman_bytes / pixels,
        "rle_ratio_vs_packed": packed_bytes / rle_bytes,
        "huffman_ratio_vs_packed": packed_bytes / huffman_bytes,
        "rle_ratio_vs_uint8": pixels / rle_bytes,
        "huffman_ratio_vs_uint8": pixels / huffman_bytes,
    }

    
