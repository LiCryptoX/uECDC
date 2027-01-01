"""NETvI encoding, VBF compression and slicing, shared by DCS and SDO.

Both parties must derive exactly the same bit strings, so the encodings live in
one module and use integer arithmetic (string concatenation silently drops
leading zeros of a prefix).
"""
import mmh3
from functools import lru_cache
from parameters import (item_size, label_size, vbf_block_bits, VBF_hash_seeds,
                        slice_number, slice_bits, slice_hash_seed, dummy_tweak_seed,
                        plain_modulus)

VBF_MASK = (1 << vbf_block_bits) - 1
SLICE_MASK = (1 << slice_bits) - 1
SLICE_TOTAL_BITS = slice_bits * slice_number


def read_dataset(path):
    records = []
    item_bound, label_bound = 2 ** item_size, 2 ** label_size
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                item, label = line.split(',')
                item, label = int(item), int(label)
                if not (0 <= label < label_bound and 0 <= item < item_bound):
                    raise ValueError('%s: entry (%d,%d) does not fit item_size=%d / label_size=%d'
                                     % (path, item, label, item_size, label_size))
                records.append((item, label))
    return records


def netvi_server(item, label):
    """X^o inputs: x || Prefix_t(u) for t in [ell]  (Eq. 7)."""
    bits = format(label, '0%db' % label_size)
    encoded = []
    prefix = 0
    for t in range(label_size):
        prefix = (prefix << 1) | int(bits[t])
        encoded.append((item << (t + 1)) | prefix)
    return encoded


def netvi_client(item, label):
    """Y^o inputs: y || (Prefix_t(v) xor 1), where xor 1 flips the last prefix bit."""
    bits = format(label, '0%db' % label_size)
    encoded = []
    prefix = 0
    for t in range(label_size):
        prefix = (prefix << 1) | int(bits[t])
        encoded.append((item << (t + 1)) | (prefix ^ 1))
    return encoded


def vbf_blocks(oprf_item):
    """X^v / Y^v: the two 46-bit blocks H3(item), H4(item)  (Eq. 8, 12)."""
    text = str(oprf_item)
    return [mmh3.hash128(text, seed, signed=False) & VBF_MASK for seed in VBF_hash_seeds]


def split_slices(stored_value):
    """Split a stored element into s slices; slice 1 is the most significant one."""
    return [(stored_value >> (SLICE_TOTAL_BITS - (k + 1) * slice_bits)) & SLICE_MASK
            for k in range(slice_number)]


@lru_cache(maxsize=4096)
def slice_value_hash(slice_value):
    """Value stored in the OKVS for a slice (H1 of the slice in Eq. 10).

    The paper writes H1 here; the value has to fit one SIMD slot, so it is
    hashed into Z_t instead of into the DH group.
    """
    return mmh3.hash(str(slice_value), slice_hash_seed, signed=False) % plain_modulus


def dummy_slices(dummy_msg, bin_index, sub_index, slot_index, used_first_slices):
    """Slices of a padding element.

    The dummy value is constant, but its first slice must differ from the other
    first slices of the same sub-bin, otherwise the OKVS keys collide.
    """
    tweak = 0
    while True:
        text = '%d|%d|%d|%d|%d' % (dummy_msg, bin_index, sub_index, slot_index, tweak)
        hashed = mmh3.hash128(text, dummy_tweak_seed, signed=False)
        slices = [(hashed >> (SLICE_TOTAL_BITS - (k + 1) * slice_bits)) & SLICE_MASK
                  for k in range(slice_number)]
        if slices[0] not in used_first_slices:
            return slices
        tweak += 1