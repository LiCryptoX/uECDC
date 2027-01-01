"""Preparation Phase of the DCS: NETvI -> DH-OPRF -> VBF -> bin insertion -> KVL."""
from time import time
from multiprocessing import Pool
import numpy as np
import pickle

from parameters import (server_set_file, number_of_hashes, cuckoo_hash_seeds,
                        cal_pax_process_num, table_size, alpha, minibin_capacity,
                        slice_number, okvs_size)
from encoding import read_dataset, netvi_server, vbf_blocks
from simple_hash import Simple_hash
import auxiliary_functions
from auxiliary_functions import cal_polycoeef_pax
from oprf import server_prf_offline_parallel, SERVER_OPRF_KEY


def preprocess(verbose=True):
    t0 = time()
    encoded = []
    for item, label in read_dataset(server_set_file):
        encoded.extend(netvi_server(item, label))
    # NETvI values are item_size+label_size <= 64 bits. Handing the OPRF pool a
    # flat buffer instead of millions of Python ints keeps the heap it forks
    # from small, so the workers share it copy-on-write instead of each copying it.
    server_set = np.array(encoded, dtype=np.uint64)
    del encoded

    PRFed_server_set = set(server_prf_offline_parallel(server_set, SERVER_OPRF_KEY))
    del server_set
    t1 = time()

    VBF_PRFed_server_set = set()
    for item in PRFed_server_set:
        VBF_PRFed_server_set.update(vbf_blocks(item))
    del PRFed_server_set

    SH = Simple_hash(cuckoo_hash_seeds)
    for item in VBF_PRFed_server_set:
        for i in range(number_of_hashes):
            SH.insert(item, i)
    del VBF_PRFed_server_set
    t2 = time()

    # store in the layout server_compute reads: one contiguous row per ciphertext.
    # Preallocating and consuming imap results as they arrive keeps only one
    # worker's shard alive next to the result, instead of all of them.
    poly_coeffs = np.empty((alpha * (minibin_capacity + 1), table_size), dtype=np.int64)
    linking = np.empty((alpha, slice_number - 1, okvs_size, table_size), dtype=np.uint32)
    bin_array = np.array_split(np.arange(table_size), cal_pax_process_num)
    bin_lists = [list(chunk) for chunk in bin_array]
    auxiliary_functions._SH = SH
    offset = 0
    with Pool(cal_pax_process_num) as pool:
        for coeff, link in pool.imap(cal_polycoeef_pax, bin_lists):
            width = coeff.shape[0]
            poly_coeffs[:, offset:offset + width] = coeff.T
            linking[:, :, :, offset:offset + width] = link.transpose(1, 3, 2, 0)
            offset += width
    del SH
    auxiliary_functions._SH = None
    t3 = time()

    with open('server_preprocessed.pkl', 'wb') as handle:
        pickle.dump((poly_coeffs, linking), handle)
    t4 = time()

    timings = {'oprf': t1 - t0, 'simple_hash': t2 - t1, 'kvl': t3 - t2,
               'write': t4 - t3, 'offline': t4 - t0}
    if verbose:
        print('*OPRF phase time:{:.2f}s'.format(timings['oprf']))
        print('*Simple hashing phase time:{:.2f}s'.format(timings['simple_hash']))
        print('*construct normal polynomial and KVL phase time: {:.2f}s'.format(timings['kvl']))
        print('*write file time:{:.2f}s'.format(timings['write']))
        print('*Server OFFLINE time {:.2f}s'.format(timings['offline']))
    return timings


if __name__ == '__main__':
    preprocess()