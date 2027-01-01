"""Socket-free run of the whole protocol: quick correctness check plus cost figures."""
import pickle
from time import time

from parameters import intersection_file
from encoding import read_dataset
from protocol import Client, server_compute, wire_size
from oprf import server_prf_online_parallel, SERVER_OPRF_KEY


def run_online(verbose=True):
    with open('server_preprocessed.pkl', 'rb') as handle:
        poly_coeffs, linking = pickle.load(handle)

    client = Client()
    t0 = time()
    request = client.oprf_request()
    returned = server_prf_online_parallel(SERVER_OPRF_KEY, request)
    client.oprf_finish(returned)
    t1 = time()

    context_bytes, enc_query, enc_K = client.build_query()
    t2 = time()

    srv_answer, z_answer = server_compute(context_bytes, enc_query, enc_K, poly_coeffs, linking)
    t3 = time()

    targets = client.localize(srv_answer, z_answer)
    t4 = time()

    real_intersection = set(read_dataset(intersection_file))
    correct = targets == real_intersection

    # measured after the protocol so serialization never lands in a timing.
    # The FHE context (encryption parameters + public key) is data-independent
    # setup, so it is excluded: only the data-dependent OPRF messages and the
    # encrypted query / response ciphertexts count as communication overhead.
    c2s = wire_size(request) + wire_size((enc_query, enc_K))
    s2c = wire_size(returned) + wire_size((srv_answer, z_answer))

    result = {'oprf_vbf_cuckoo': t1 - t0, 'encrypt': t2 - t1, 'server_compute': t3 - t2,
              'decrypt': t4 - t3, 'client_online': t2 - t0 + t4 - t3,
              'server_online': t3 - t2, 'c2s_bytes': c2s, 's2c_bytes': s2c,
              'correct': correct, 'recovered': len(targets), 'expected': len(real_intersection)}
    if verbose:
        print('*DH-OPRF + VBF + cuckoo hashing time:{:.2f}s'.format(result['oprf_vbf_cuckoo']))
        print('*Computing ciphertext time:{:.2f}s'.format(result['encrypt']))
        print('*Calculate all homomorphic operations time:{:.2f}s'.format(result['server_compute']))
        print('*Decrypt data to obtain intersection results time:{:.2f}s'.format(result['decrypt']))
        print('*Intersection recovered correctly: {}'.format(correct))
        if not correct:
            print('    missed: {}   false positives: {}'.format(
                len(real_intersection - targets), len(targets - real_intersection)))
        print('*Client ONLINE computation time {:.2f}s'.format(result['client_online']))
        print('*Server ONLINE computation time {:.2f}s'.format(result['server_online']))
        print('*Communication size:')
        print('    ~ Client --> Server:  {:.2f} MB'.format(c2s / 2 ** 20))
        print('    ~ Server --> Client:  {:.2f} MB'.format(s2c / 2 ** 20))
    return result


if __name__ == '__main__':
    run_online()