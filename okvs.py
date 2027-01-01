"""OKVS of Fig. "Oblivious key-value stores", instantiated over Z_t.

row(k) = H5(k) || H6(k) is a binary vector: H5 gives `okvs_weight` positions in
the sparse part, H6 gives the dense bits. Decode(S, k) = row(k) . S mod t, which
is exactly what the DCS evaluates homomorphically with BFV.Add / Multiply-Plain
(Eq. 14). The authors' C++ rrokvs binding cannot be used here: its Baxos is linear
over GF(2^128), so its decode is a XOR, not a Z_t inner product.

Encode solves M . L = V by Gauss elimination over Z_t and fills the free columns
uniformly at random, so the encoding is uniform over Z_t^r for random values
(obliviousness) and decoding an unknown key returns a uniform value.
"""
import numpy as np
import mmh3
from functools import lru_cache
from math import ceil, log2
from parameters import (plain_modulus, okvs_weight, okvs_sparse_bits, okvs_dense_bits,
                        okvs_size, okvs_sparse_seeds, okvs_dense_seed, slice_bits)

DENSE_MASK = (1 << okvs_dense_bits) - 1
INV_MOD = 1.0 / plain_modulus
_ROW_TABLE = None


def _mod(x):
    """x mod t for float64 holding exact integers.

    numpy's float remainder calls fmod, which dominates the elimination. The
    reciprocal is off by at most one ulp, so floor can only be wrong by one at an
    exact multiple of t; the two conditional fixes repair that.
    """
    r = x - plain_modulus * np.floor(x * INV_MOD)
    np.subtract(r, plain_modulus, out=r, where=r >= plain_modulus)
    np.add(r, plain_modulus, out=r, where=r < 0)
    return r


def _mod_inplace(x):
    x -= plain_modulus * np.floor(x * INV_MOD)
    np.subtract(x, plain_modulus, out=x, where=x >= plain_modulus)
    np.add(x, plain_modulus, out=x, where=x < 0)
    return x


def _modinv(x):
    """Fermat inverse over Z_t, vectorised. t - 2 = 65535 is 16 one bits."""
    t = plain_modulus
    r = np.ones_like(x)
    b = x.copy()
    e = t - 2
    while e:
        if e & 1:
            r = _mod(r * b)
        b = _mod(b * b)
        e >>= 1
    return r


def row_table():
    """row(k) for every possible slice value, as a {0,1} matrix over Z_t."""
    global _ROW_TABLE
    if _ROW_TABLE is None:
        _ROW_TABLE = np.array([row_vector(k) for k in range(1 << slice_bits)],
                              dtype=np.float64)
    return _ROW_TABLE


@lru_cache(maxsize=4096)
def row(key):
    """Return (sparse positions, dense bits) of row(key)."""
    text = str(key)
    values = (mmh3.hash64(text, okvs_sparse_seeds[0], signed=False)
              + mmh3.hash64(text, okvs_sparse_seeds[1], signed=False))
    positions = []
    for value in values:
        pos = value % okvs_sparse_bits
        while pos in positions:
            pos = (pos + 1) % okvs_sparse_bits
        positions.append(pos)
        if len(positions) == okvs_weight:
            break
    dense = mmh3.hash128(text, okvs_dense_seed, signed=False) & DENSE_MASK
    return tuple(positions), dense


def row_vector(key):
    """Dense {0,1}^r representation of row(key), used by the SDO to build K-bar."""
    positions, dense = row(key)
    vector = np.zeros(okvs_size, dtype=np.int64)
    vector[list(positions)] = 1
    vector[okvs_sparse_bits:] = [(dense >> b) & 1 for b in range(okvs_dense_bits)]
    return vector


def encode(keys, values):
    """values: n x k matrix over Z_t. Returns L (r x k) with row(k_i).L = values[i].

    n = b is tiny, so the elimination runs on plain Python lists: at this size the
    per-call overhead of numpy (outer, nonzero, fancy-index swaps) dominates the
    actual arithmetic. Forward elimination + back-substitution, free columns drawn
    uniformly so the encoding stays oblivious.
    """
    n = len(keys)
    if len(set(keys)) != n:
        raise ValueError('OKVS keys must be distinct within a sub-bin')
    t = plain_modulus
    width = len(values[0])
    R = okvs_size
    aug = []
    for i, key in enumerate(keys):
        positions, dense = row(key)
        a = [0] * R
        for p in positions:
            a[p] = 1
        for b in range(okvs_dense_bits):
            if (dense >> b) & 1:
                a[okvs_sparse_bits + b] = 1
        a.extend(int(v) % t for v in values[i])
        aug.append(a)

    pivots = []
    rank = 0
    for col in range(R):
        if rank == n:
            break
        pr = -1
        for i in range(rank, n):
            if aug[i][col]:
                pr = i
                break
        if pr < 0:
            continue
        if pr != rank:
            aug[rank], aug[pr] = aug[pr], aug[rank]
        ar = aug[rank]
        inv = pow(ar[col], -1, t)
        if inv != 1:
            for c in range(col, R + width):
                ar[c] = ar[c] * inv % t
        for i in range(rank + 1, n):
            ai = aug[i]
            f = ai[col]
            if f:
                for c in range(col, R + width):
                    ai[c] = (ai[c] - f * ar[c]) % t
        pivots.append(col)
        rank += 1
    if rank < n:
        return None

    pivot_set = set(pivots)
    free = [c for c in range(R) if c not in pivot_set]
    linking = [[0] * width for _ in range(R)]
    free_values = np.random.randint(0, t, (len(free), width)).tolist()
    for c, fv in zip(free, free_values):
        linking[c] = fv
    for i in range(n - 1, -1, -1):
        ai = aug[i]
        pc = pivots[i]
        out = linking[pc]
        for w in range(width):
            s = ai[R + w]
            for c in range(pc + 1, R):
                if ai[c]:
                    s -= ai[c] * linking[c][w]
            out[w] = s % t
    return linking


def encode_batch(keys, values):
    """Encode many sub-bins at once. keys: (B, n) ints, values: (B, n, k) over Z_t.

    Returns (L, failed) with L of shape (B, r, k). The sparse columns are always
    free, so their random contribution moves to the right-hand side and the
    elimination only carries the dense columns. Pivots are chosen per sub-bin by
    Gauss-Jordan with row swaps; finished sub-bins drop out of the active set.

    Only the first Dp dense columns are eligible as pivots. The solution space
    has dimension r-n whichever columns are designated free, so the encoding
    stays uniform, but the elimination carries Dp+k instead of D+k columns per
    row -- and it is memory traffic, not arithmetic, that bounds this loop.
    """
    keys = np.asarray(keys)
    values = np.asarray(values, dtype=np.float64)
    B, n, width = values.shape
    t = plain_modulus
    R = okvs_size
    S = okvs_sparse_bits
    D = R - S
    # dominant rank failure is two identical rows, of probability C(n,2)*2^-Dp;
    # this keeps it near 2^-11, where the scalar fallback costs under 2% extra
    Dp = min(D, ceil(log2(n * (n + 1) / 2 * 2048)))
    rows = row_table()[keys]
    linking = np.random.randint(0, t, (B, R, width)).astype(np.float64)
    rhs = _mod(values - np.matmul(rows[:, :, :S], linking[:, :S, :])
               - np.matmul(rows[:, :, S + Dp:], linking[:, S + Dp:, :]))
    aug = np.concatenate([rows[:, :, S:S + Dp], rhs], axis=2)

    rank = np.zeros(B, dtype=np.int64)
    pivots = np.full((B, n), -1, dtype=np.int64)
    active = np.arange(B)
    ridx = np.arange(n)[None, :]
    scratch = np.empty((B, n, Dp + width))
    for col in range(Dp):
        if active.size == 0:
            break
        cand = (aug[active, :, col] != 0) & (ridx >= rank[active, None])
        has = cand.any(1)
        hit = active[has]
        if hit.size:
            rr = rank[hit]
            pp = cand.argmax(1)[has]
            tmp = aug[hit, rr, :].copy()
            aug[hit, rr, :] = aug[hit, pp, :]
            aug[hit, pp, :] = tmp
            aug[hit, rr, :] = _mod(aug[hit, rr, :] * _modinv(aug[hit, rr, col])[:, None])
            pivot_row = aug[hit, rr, :]
            factor = aug[hit, :, col] * (ridx != rr[:, None])
            block = scratch[:hit.size]
            np.multiply(factor[:, :, None], pivot_row[:, None, :], out=block)
            np.subtract(aug[hit], block, out=block)
            aug[hit] = _mod_inplace(block)
            rank[hit] += 1
            pivots[hit, rr] = col
        active = active[rank[active] < n]

    bidx = np.arange(B)[:, None]
    dense = linking[:, S:S + Dp, :]
    # aug's pivot columns are the identity, so the full dot product already
    # contains the random pivot entry; adding it back cancels it out.
    full = np.matmul(aug[:, :, :Dp], dense)
    old = dense[bidx, pivots, :]
    dense[bidx, pivots, :] = _mod(aug[:, :, Dp:] - full + old)
    return linking, rank != n


def decode(key, linking):
    """Plain-text Decode, used only to check correctness."""
    linking = np.asarray(linking)
    positions, dense = row(key)
    out = linking[list(positions)].sum(axis=0)
    for b in range(okvs_dense_bits):
        if (dense >> b) & 1:
            out = out + linking[okvs_sparse_bits + b]
    return out % plain_modulus