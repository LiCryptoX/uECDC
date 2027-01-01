"""Two-dimensional hash table T of the DCS (Hash-based Bin Insertion).

Permutation-based hashing: only the high 46-log2(m) bits of a block are stored,
the low log2(m) bits are XORed into the bin index (Eq. 9).
"""
import mmh3
import numpy as np
from parameters import output_bits, bin_capacity

mask_of_power_of_2 = 2 ** output_bits - 1


def location(seed, item):
    item_left = item >> output_bits
    item_right = item & mask_of_power_of_2
    hash_item_left = mmh3.hash(str(item_left), seed, signed=False) >> (32 - output_bits)
    return hash_item_left ^ item_right


class Simple_hash():

    def __init__(self, cuckoo_hash_seed):
        self.no_bins = 2 ** output_bits
        # A flat buffer, not a list of lists of ints: the offline workers inherit
        # this table through fork, and touching millions of inherited int objects
        # would copy-on-write one heap page per worker per object.
        self.simple_hashed_data = np.zeros((self.no_bins, bin_capacity), dtype=np.uint64)
        self.occurences = [0 for i in range(self.no_bins)]
        self.bin_capacity = bin_capacity
        self.cuckoo_hash_seed = cuckoo_hash_seed

    def insert(self, item, i):
        loc = location(self.cuckoo_hash_seed[i], item)
        occ = self.occurences[loc]
        if occ >= self.bin_capacity:
            raise RuntimeError('bin %d overflows B=%d: increase bin_capacity or output_bits'
                               % (loc, self.bin_capacity))
        self.simple_hashed_data[loc, occ] = item >> output_bits
        self.occurences[loc] = occ + 1

    def bin_items(self, bin_index):
        return self.simple_hashed_data[bin_index, :self.occurences[bin_index]].tolist()