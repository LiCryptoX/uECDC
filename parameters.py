from math import ceil, log2

from estimate_bincapacity import required_capacity, no_of_balls

# security parameter lambda and statistical security parameter
security_bits = 128
stat_security_bits = 40

# sizes of databases of server and client
# size of intersection should be less than size of client's database
server_size = 65536
client_size = 1024
intersection_size = 200

# bit-lengths of data (L) and labels (ell)
item_size = 32
label_size = 1

# 'diabetes', 'mnist', or 'random' for the files written by set_gen.py
dataset = 'random'
if dataset == 'random':
    server_set_file = 'server_set.csv'
    client_set_file = 'client_set.csv'
    intersection_file = 'intersection.csv'
else:
    server_set_file = './datasets/server_%s.csv' % dataset
    client_set_file = './datasets/client_%s.csv' % dataset
    intersection_file = './datasets/intersection_%s.csv' % dataset

# seeds of the hash family
# H3,H4 (VBF), H7,H8,H9 (permutation-based simple/cuckoo hashing)
VBF_hash_seeds = [1111111111, 2222222222]
cuckoo_hash_seeds = [123456789, 10111213141516, 17181920212223]
# H5 (sparse part of the OKVS row), H6 (dense part of the OKVS row)
okvs_sparse_seeds = [66666, 77777]
okvs_dense_seed = 88888
# hash applied to the 2nd..s-th slices before they are stored as OKVS values
slice_hash_seed = 55555
dummy_tweak_seed = 99999

number_of_hashes = 3

# VBF: k=2 blocks of 46 bits each (Subsec. VBF)
vbf_block_bits = 46
no_of_vbfhashes = 2

# ---------------------------------------------------------------------------
# Table geometry, derived from (I, J, label_size).
#
# m = 2^output_bits is both the number of bins and the BFV polynomial degree,
# so one ciphertext packs the whole table and SEAL caps it at 32768.
# The client cuckoo-hashes 2*J*label_size VBF blocks into m bins; m = 8x that
# count keeps the load at 12.5%, which is the author's setting (m=2^14 at
# J=1024, 2^13 at J=512, 2^12 at J=256).
# B is the 2^-stat_security_bits union bound of estimate_bincapacity.py,
# rounded up to a multiple of the sub-bin capacity b.
# ---------------------------------------------------------------------------
_client_blocks = no_of_vbfhashes * client_size * label_size
_balls = no_of_balls(server_size, label_size, number_of_hashes, no_of_vbfhashes)

output_bits = 12
while output_bits < 15 and 2 ** output_bits < 8 * _client_blocks:
    output_bits += 1
table_size = 2 ** output_bits

# sub-bin capacity b and window base = 2^ell. b <= base-1 makes logB_ell = 1,
# so every power is sent directly and no ciphertext-ciphertext product occurs.
minibin_capacity = 7
ell = 3
bin_capacity = ceil(required_capacity(table_size, _balls, stat_security_bits)
                    / minibin_capacity) * minibin_capacity
alpha = bin_capacity // minibin_capacity

# The linking tensor is m*alpha*R*(s-1) uint32 values. Above ~1 GiB it no
# longer fits comfortably next to its transposed copy, so widen the sub-bins:
# b=15 with base=16 halves alpha and the number of response ciphertexts.
if table_size * alpha * 49 * 3 * 4 > 2 ** 30:
    minibin_capacity = 15
    ell = 4
    bin_capacity = ceil(required_capacity(table_size, _balls, stat_security_bits)
                        / minibin_capacity) * minibin_capacity
    alpha = bin_capacity // minibin_capacity

base = 2 ** ell
logB_ell = int(log2(minibin_capacity) / ell) + 1

# permutation-based hashing stores only the high 46-log2(m) bits of a block
stored_item_bits = vbf_block_bits - output_bits

# number of slices s and bit-length of one slice
slice_number = 4
slice_bits = ceil(stored_item_bits / slice_number)

# OKVS parameters (Fig. Oblivious key-value stores)
okvs_weight = 3
okvs_sparse_bits = ceil(1.23 * minibin_capacity)
# the footnote formula for r* returns 280 at n=b=7, which is larger than r'=9;
# 40 dense bits gave no rank failure in 30000 encodings of 7 random keys
# (and none in 3000 encodings each of 15, 23 and 31 random keys)
okvs_dense_bits = stat_security_bits
okvs_size = okvs_sparse_bits + okvs_dense_bits

# dummy values used to pad the two tables (Preparation Phase / Cuckoo Hash Mapping)
dummy_msg_server = 2 ** 47 - 1
dummy_msg_client = 2 ** 46

# BFV parameters. m = poly_modulus_degree, so one ciphertext packs all m bins.
# SEAL stores each RNS prime in a 64-bit word, so the ciphertext size grows with
# the NUMBER of primes. K-bar only needs Multiply-Plain and Add, and with
# base >= b the windowing sends every power directly, so no ciphertext-ciphertext
# multiplication happens anywhere and two primes suffice.
plain_modulus = 65537
poly_modulus_degree = table_size
# SEAL caps the total coeff-modulus width at 109 bits for N=4096 and 218 for
# N=8192, so the two 60-bit primes only fit from N=8192 upwards.
coeff_mod_bit_sizes = [54, 54] if poly_modulus_degree <= 4096 else [60, 60]

# number of processes used by the offline preprocessing
cal_pax_process_num = 8

assert bin_capacity % alpha == 0, 'B must be a multiple of N'
assert minibin_capacity <= base - 1, 'b <= base-1 keeps logB_ell = 1 (two RNS primes)'
assert poly_modulus_degree == table_size, 'SIMD packing requires m = poly_modulus_degree'
assert poly_modulus_degree >= 4096, 'SEAL requires poly_modulus_degree >= 4096'
assert poly_modulus_degree <= 32768, 'SEAL allows poly_modulus_degree <= 32768'
assert (plain_modulus - 1) % (2 * poly_modulus_degree) == 0, 'BFV batching needs t = 1 mod 2N'
assert slice_bits * slice_number >= stored_item_bits
assert slice_bits < log2(plain_modulus), 'a slice must fit in one SIMD slot'
assert slice_bits * slice_number <= 128, 'dummy slices are drawn from a 128-bit hash'
assert okvs_weight <= 4
"""
The offline phase aborts with an explicit message if a bin overflows or if two
elements with the same first slice cannot be separated into different sub-bins.
In that case increase bin_capacity / alpha or output_bits.
"""