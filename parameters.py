from math import ceil, log2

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

# hash table length m = 2 ** output_bits
# 14 when client_size=1024; 13 when client_size=512; 12 when client_size=256
output_bits = 14
table_size = 2 ** output_bits
number_of_hashes = 3

# VBF: k=2 blocks of 46 bits each (Subsec. VBF)
vbf_block_bits = 46
# permutation-based hashing stores only the high 46-log2(m) bits of a block
stored_item_bits = vbf_block_bits - output_bits

# two-dimensional hash table: B = b * N
# B must cover the union bound of estimate_bincapacity.py and be a multiple of N
bin_capacity = 112
alpha = 16
minibin_capacity = bin_capacity // alpha

# number of slices s and bit-length of one slice
slice_number = 4
slice_bits = ceil(stored_item_bits / slice_number)

# OKVS parameters (Fig. Oblivious key-value stores)
okvs_weight = 3
okvs_sparse_bits = ceil(1.23 * minibin_capacity)
# the footnote formula for r* returns 280 at n=b=7, which is larger than r'=9;
# 40 dense bits gave no rank failure in 30000 encodings of 7 random keys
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
coeff_mod_bit_sizes = [60, 60]

# windowing parameter: window base = 2 ** ell
ell = 3
base = 2 ** ell
logB_ell = int(log2(minibin_capacity) / ell) + 1

# number of processes used by the offline preprocessing
cal_pax_process_num = 8

assert bin_capacity % alpha == 0, 'B must be a multiple of N'
assert poly_modulus_degree == table_size, 'SIMD packing requires m = poly_modulus_degree'
assert poly_modulus_degree >= 4096, 'SEAL requires poly_modulus_degree >= 4096'
assert slice_bits * slice_number >= stored_item_bits
assert slice_bits < log2(plain_modulus), 'a slice must fit in one SIMD slot'
assert slice_bits * slice_number <= 128, 'dummy slices are drawn from a 128-bit hash'
assert okvs_weight <= 4
"""
The offline phase aborts with an explicit message if a bin overflows or if two
elements with the same first slice cannot be separated into different sub-bins.
In that case increase bin_capacity / alpha or output_bits.
"""