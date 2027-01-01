"""DH-OPRF (Subsec. DH-OPRF): H1 hashes into the group, H2 maps a point to 2*lambda bits.

The receiver blinds with beta, the sender applies its key k, the receiver unblinds
with beta^-1 and hashes. Neither party learns the other's input.

Scalar multiplication runs in p192.c (Jacobian coordinates, one inversion per
point instead of one per step); build it with
    gcc -O2 -shared -fPIC -o p192.so p192.c
"""
import ctypes
import hashlib
import os
from multiprocessing import Pool

import gmpy2
from fastecdsa.curve import P192

from parameters import security_bits

curve_used = P192
prime_of_curve_equation = curve_used.p
order_of_generator = curve_used.q

number_of_processes = 8

# fixed demo keys: k belongs to the DCS, beta to the SDO
SERVER_OPRF_KEY = 1234567891011121314151617181920
CLIENT_BLINDING_KEY = 12345678910111213141516171819222222222222

H2_BITS = 2 * security_bits
H2_MASK = (1 << H2_BITS) - 1

_P = gmpy2.mpz(prime_of_curve_equation)
_B = gmpy2.mpz(curve_used.b)
_SQRT_EXP = (prime_of_curve_equation + 1) // 4

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p192.so'))
_lib.p192_mul_batch.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
_lib.p192_mul_batch.restype = ctypes.c_int


def H1(item):
    """Hash an integer into the curve group (try-and-increment), return (x, y)."""
    message = str(item).encode()
    for counter in range(256):
        x = int.from_bytes(hashlib.sha256(message + bytes([counter])).digest(), 'big')
        x %= prime_of_curve_equation
        xm = gmpy2.mpz(x)
        rhs = (xm * xm * xm - 3 * xm + _B) % _P
        y = gmpy2.powmod(rhs, _SQRT_EXP, _P)
        if y * y % _P == rhs:
            return x, int(y)
    raise ValueError('hash-to-curve failed')


def H2(x, y):
    digest = hashlib.sha256(('%d,%d' % (x, y)).encode()).digest()
    return int.from_bytes(digest, 'big') & H2_MASK


def _mul_batch(pairs, scalar):
    """scalar * P for every (x, y) in pairs, in one call into p192.c."""
    n = len(pairs)
    if n == 0:
        return []
    buf = bytearray(48 * n)
    for i, (x, y) in enumerate(pairs):
        buf[48 * i:48 * i + 24] = x.to_bytes(24, 'big')
        buf[48 * i + 24:48 * i + 48] = y.to_bytes(24, 'big')
    out = ctypes.create_string_buffer(48 * n)
    key = (scalar % order_of_generator).to_bytes(24, 'big')
    if _lib.p192_mul_batch(bytes(buf), key, out, n):
        raise ValueError('OPRF input point is not on P-192')
    raw = out.raw
    return [(int.from_bytes(raw[48 * i:48 * i + 24], 'big'),
             int.from_bytes(raw[48 * i + 24:48 * i + 48], 'big')) for i in range(n)]


def server_prf_offline(keyed_items):
    key, items = keyed_items
    return [H2(x, y) for x, y in _mul_batch([H1(item) for item in items], key)]


def server_prf_offline_parallel(items, key):
    return _parallel(server_prf_offline, items, key)


def client_prf_offline(item, blinding_scalar):
    """beta * H1(item), sent to the DCS."""
    return list(_mul_batch([H1(item)], blinding_scalar)[0])


def server_prf_online(keyed_points):
    key, points = keyed_points
    return [list(point) for point in _mul_batch(points, key)]


def server_prf_online_parallel(key, pairs):
    return _parallel(server_prf_online, pairs, key)


def client_prf_online(blinded_points):
    key_inverse, points = blinded_points
    return [H2(x, y) for x, y in _mul_batch(points, key_inverse)]


def client_prf_online_parallel(key_inverse, pairs):
    return _parallel(client_prf_online, pairs, key_inverse)


def _parallel(function, items, key):
    division = len(items) // number_of_processes
    chunks = [items[i * division:(i + 1) * division] for i in range(number_of_processes)]
    remainder = len(items) % number_of_processes
    if remainder:
        chunks.append(items[number_of_processes * division:])
    chunks = [chunk for chunk in chunks if len(chunk)]
    with Pool(number_of_processes) as pool:
        outputs = pool.map(function, [(key, chunk) for chunk in chunks])
    return [value for output in outputs for value in output]