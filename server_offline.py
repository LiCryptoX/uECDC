"""Preparation Phase of the DCS: NETvI -> DH-OPRF -> VBF -> bin insertion -> KVL."""
from time import time
from multiprocessing import Pool
from functools import partial
import numpy as np
import pickle

from parameters import (server_set_file, number_of_hashes, cuckoo_hash_seeds,
                        cal_pax_process_num, table_size)
from encoding import read_dataset, netvi_server, vbf_blocks
from simple_hash import Simple_hash
from auxiliary_functions import cal_polycoeef_pax
from oprf import server_prf_offline_parallel, SERVER_OPRF_KEY

t0 = time()
server_set = []
for item, label in read_dataset(server_set_file):
    server_set.extend(netvi_server(item, label))

PRFed_server_set = set(server_prf_offline_parallel(server_set, SERVER_OPRF_KEY))
t1 = time()
print('*OPRF phase time:{:.2f}s'.format(t1 - t0))

VBF_PRFed_server_set = set()
for item in PRFed_server_set:
    VBF_PRFed_server_set.update(vbf_blocks(item))

SH = Simple_hash(cuckoo_hash_seeds)
for item in VBF_PRFed_server_set:
    for i in range(number_of_hashes):
        SH.insert(item, i)
t2 = time()
print('*Simple hashing phase time:{:.2f}s'.format(t2 - t1))

bin_array = np.array_split(np.arange(table_size), cal_pax_process_num)
bin_lists = [list(chunk) for chunk in bin_array]
with Pool(cal_pax_process_num) as pool:
    outputs = pool.map(partial(cal_polycoeef_pax, SH=SH), bin_lists)
poly_coeffs = []
linking = []
for output in outputs:
    poly_coeffs += output[0]
    linking += output[1]
linking_array = np.array(linking, dtype=np.uint32)
t3 = time()

with open('server_preprocessed.pkl', 'wb') as handle:
    pickle.dump((poly_coeffs, linking_array), handle)
t4 = time()
print('*construct normal polynomial and KVL phase time: {:.2f}s'.format(t3 - t2))
print('*write file time:{:.2f}s'.format(t4 - t3))
print('*Server OFFLINE time {:.2f}s'.format(t4 - t0))