"""Union-bound estimate of the bin capacity B needed by the two-dimensional table.

Pr[any bin receives more than B balls] <= 2^-stat_security_bits, for
d = (VBF blocks) * (hash functions) * (NETvI prefixes) * (server items) balls
thrown into m bins.
"""
from math import log2, comb
from parameters import (table_size, server_size, label_size, number_of_hashes,
                        stat_security_bits, bin_capacity, alpha)

no_of_vbfhashes = 2
m = table_size
d = no_of_vbfhashes * number_of_hashes * server_size * label_size

remaining = m ** d
power = (m - 1) ** d
capacity = 0
while True:
    remaining -= comb(d, capacity) * power
    if int(log2(m ** (d - 1)) - log2(remaining)) >= stat_security_bits:
        break
    capacity += 1
    power //= (m - 1)

print('m = {}, balls = {}'.format(m, d))
print('bin_capacity = {} (current setting: {})'.format(capacity, bin_capacity))
print('sub-bin capacity b = B/N = {} with N = {}'.format(bin_capacity // alpha, alpha))
if bin_capacity < capacity:
    print('WARNING: current bin_capacity is below the 2^-{} bound'.format(stat_security_bits))