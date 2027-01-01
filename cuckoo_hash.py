"""Cuckoo hash table H of the SDO (Cuckoo Hash Mapping), h = 3.

Only the shortened element d-dot is stored; the hash function that placed it is
kept in a local side table so the original block can be reconstructed (H_* in
Eq. 15).
"""
from random import randint
import math
import mmh3
from parameters import output_bits, number_of_hashes

mask_of_power_of_2 = 2 ** output_bits - 1


def location(seed, item):
    item_left = item >> output_bits
    item_right = item & mask_of_power_of_2
    hash_item_left = mmh3.hash(str(item_left), seed, signed=False) >> (32 - output_bits)
    return hash_item_left ^ item_right


def reconstruct_item(stored_item, current_location, seed):
    hashed_item_left = mmh3.hash(str(stored_item), seed, signed=False) >> (32 - output_bits)
    item_right = hashed_item_left ^ current_location
    return (stored_item << output_bits) + item_right


def rand_point(bound, i):
    value = randint(0, bound - 1)
    while value == i:
        value = randint(0, bound - 1)
    return value


class Cuckoo():

    def __init__(self, cuckoo_hash_seed):
        self.number_of_bins = 2 ** output_bits
        self.recursion_depth = int(8 * math.log(self.number_of_bins) / math.log(2))
        self.data_structure = [None for j in range(self.number_of_bins)]
        self.hash_index = [None for j in range(self.number_of_bins)]
        self.cuckoo_hash_seed = cuckoo_hash_seed

    def insert(self, item):
        index = randint(0, number_of_hashes - 1)
        current_item = item
        for _ in range(self.recursion_depth):
            loc = location(self.cuckoo_hash_seed[index], current_item)
            evicted = self.data_structure[loc]
            evicted_index = self.hash_index[loc]
            self.data_structure[loc] = current_item >> output_bits
            self.hash_index[loc] = index
            if evicted is None:
                return
            current_item = reconstruct_item(evicted, loc, self.cuckoo_hash_seed[evicted_index])
            index = rand_point(number_of_hashes, evicted_index)
        raise RuntimeError('cuckoo hashing aborted: increase output_bits')