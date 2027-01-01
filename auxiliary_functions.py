"""Homomorphic helpers (windowing, polynomial coefficients) and the KVL step."""
import numpy as np
from parameters import (plain_modulus, alpha, minibin_capacity, base,
                        logB_ell, dummy_msg_server, slice_number, okvs_size)
from encoding import split_slices, dummy_slices, slice_value_hash
import okvs


def int2base(n, b):
    if n < b:
        return [n]
    return [n % b] + int2base(n // b, b)


def low_depth_multiplication(vector):
    L = len(vector)
    if L == 1:
        return vector[0]
    if L == 2:
        return vector[0] * vector[1]
    vec = [vector[2 * i] * vector[2 * i + 1] for i in range(L // 2)]
    if L % 2 == 1:
        vec.append(vector[L - 1])
    return low_depth_multiplication(vec)


def power_reconstruct(window, exponent):
    e_base_coef = int2base(exponent, base)
    necessary_powers = []
    for j, x in enumerate(e_base_coef):
        if x >= 1:
            necessary_powers.append(window[x - 1][j])
    return low_depth_multiplication(necessary_powers)


def windowing(y, bound, modulus):
    windowed_y = [[None for j in range(logB_ell)] for i in range(base - 1)]
    for j in range(logB_ell):
        for i in range(base - 1):
            if (i + 1) * base ** j - 1 < bound:
                windowed_y[i][j] = pow(y, (i + 1) * base ** j, modulus)
    return windowed_y


def coeffs_from_roots_batch(roots, modulus):
    """Batched coeffs_from_roots. roots: (B, n) -> (B, n+1), highest degree first."""
    roots = np.asarray(roots, dtype=np.float64)
    coefficients = np.ones((roots.shape[0], 1), dtype=np.float64)
    for j in range(roots.shape[1]):
        nxt = np.zeros((roots.shape[0], coefficients.shape[1] + 1), dtype=np.float64)
        nxt[:, :-1] = coefficients
        nxt[:, 1:] -= coefficients * roots[:, j:j + 1]
        coefficients = okvs._mod(nxt)
    return coefficients


def assign_subbins(real_items, bin_index):
    """Split a bin into N sub-bins of b elements with distinct first slices (Eq. 9-10)."""
    subbins = [[] for _ in range(alpha)]
    used_first = [set() for _ in range(alpha)]
    for value in real_items:
        slices = split_slices(value)
        for i in range(alpha):
            if len(subbins[i]) < minibin_capacity and slices[0] not in used_first[i]:
                subbins[i].append(slices)
                used_first[i].add(slices[0])
                break
        else:
            raise RuntimeError('bin %d: cannot separate first slices, increase alpha' % bin_index)
    for i in range(alpha):
        for slot in range(len(subbins[i]), minibin_capacity):
            slices = dummy_slices(dummy_msg_server, bin_index, i, slot, used_first[i])
            subbins[i].append(slices)
            used_first[i].add(slices[0])
    return subbins


_SH = None


def cal_polycoeef_pax(bin_list):
    """Normal polynomials P_{i,j} and slice-linking matrices L_{i,j} of the given bins.

    The table is read from _SH, which the parent sets before forking: pickling
    it into every task would copy hundreds of MB at the larger configurations.
    Sub-bins are built one chunk at a time and written straight into the
    preallocated result, so a worker never holds its output twice.
    """
    SH = _SH
    bins = len(bin_list)
    coeff_out = np.empty((bins, alpha * (minibin_capacity + 1)), dtype=np.int64)
    link_out = np.empty((bins, alpha, okvs_size, slice_number - 1), dtype=np.uint32)
    step = max(1, 4096 // alpha)
    for start in range(0, bins, step):
        chunk = bin_list[start:start + step]
        flat = []
        for bin_index in chunk:
            real_items = SH.bin_items(bin_index)
            flat.extend(assign_subbins(real_items, bin_index))
        keys = np.array([[slices[0] for slices in subbin] for subbin in flat], dtype=np.int64)
        values = np.array([[[slice_value_hash(slices[t]) for t in range(1, slice_number)]
                            for slices in subbin] for subbin in flat], dtype=np.int64)
        link_batch, failed = okvs.encode_batch(keys, values)
        for i in np.nonzero(failed)[0]:
            link_batch[i] = okvs.encode(list(keys[i]), values[i])
        coeff_batch = coeffs_from_roots_batch(keys, plain_modulus)
        stop = start + len(chunk)
        coeff_out[start:stop] = coeff_batch.reshape(len(chunk), alpha * (minibin_capacity + 1))
        link_out[start:stop] = link_batch.reshape(len(chunk), alpha, okvs_size, slice_number - 1)
    return coeff_out, link_out