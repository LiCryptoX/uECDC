"""Union-bound estimate of the bin capacity B needed by the two-dimensional table.

Pr[any bin receives more than B balls] <= 2^-stat_security_bits, for
d = (VBF blocks) * (hash functions) * (NETvI prefixes) * (server items) balls
thrown into m bins.

The per-bin count is Binomial(d, 1/m). Everything is computed in log space:
the direct form needs m**d and comb(d, k), which are unusable once d reaches
the millions (I = 2^18 with 10-bit labels gives d ~ 1.6e7).
"""
from math import log, log1p, log2, sqrt, exp


def required_capacity(m, d, security_bits):
    """Smallest B whose union bound over the m bins is <= 2^-security_bits."""
    mean = d / m
    kmax = int(mean + 40 * sqrt(mean) + 200)
    logp = log(1.0 / m)
    log1mp = log1p(-1.0 / m)

    logterms = []
    log_choose = 0.0
    for k in range(kmax + 1):
        if k:
            log_choose += log(d - k + 1) - log(k)
        logterms.append(log_choose + k * logp + (d - k) * log1mp)

    tail = [float('-inf')] * (kmax + 2)
    for k in range(kmax, -1, -1):
        prev, cur = tail[k + 1], logterms[k]
        if prev == float('-inf'):
            tail[k] = cur
        else:
            hi, lo = (prev, cur) if prev > cur else (cur, prev)
            tail[k] = hi + log1p(exp(lo - hi))

    target = -security_bits * log(2) - log(m)
    for capacity in range(kmax + 1):
        if tail[capacity + 1] <= target:
            return capacity
    raise ValueError('no capacity below %d meets the 2^-%d bound' % (kmax, security_bits))


def no_of_balls(server_size, label_size, number_of_hashes, no_of_vbfhashes=2):
    return no_of_vbfhashes * number_of_hashes * server_size * label_size


if __name__ == '__main__':
    from parameters import (table_size, server_size, label_size, number_of_hashes,
                            stat_security_bits, bin_capacity, alpha)

    d = no_of_balls(server_size, label_size, number_of_hashes)
    capacity = required_capacity(table_size, d, stat_security_bits)
    print('m = {}, balls = {}'.format(table_size, d))
    print('bin_capacity = {} (current setting: {})'.format(capacity, bin_capacity))
    print('sub-bin capacity b = B/N = {} with N = {}'.format(bin_capacity // alpha, alpha))
    if bin_capacity < capacity:
        print('WARNING: current bin_capacity is below the 2^-{} bound'.format(stat_security_bits))