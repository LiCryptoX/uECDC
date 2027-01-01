"""Socket-free run of the whole protocol: quick correctness check plus cost figures."""
import pickle
import zlib
from time import time

from parameters import intersection_file
from encoding import read_dataset
from protocol import Client, server_compute
from oprf import server_prf_online_parallel, SERVER_OPRF_KEY


def wire_size(payload):
    return len(zlib.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)))


with open('server_preprocessed.pkl', 'rb') as handle:
    poly_coeffs, linking = pickle.load(handle)

client = Client()
t0 = time()
request = client.oprf_request()
c2s_oprf = wire_size(request)
returned = server_prf_online_parallel(SERVER_OPRF_KEY, request)
s2c_oprf = wire_size(returned)
client.oprf_finish(returned)
t1 = time()
print('*DH-OPRF + VBF + cuckoo hashing time:{:.2f}s'.format(t1 - t0))

context_bytes, enc_query, enc_K = client.build_query()
t2 = time()
print('*Computing ciphertext time:{:.2f}s'.format(t2 - t1))
c2s_query = wire_size((context_bytes, enc_query, enc_K))

srv_answer, z_answer = server_compute(context_bytes, enc_query, enc_K, poly_coeffs, linking)
t3 = time()
print('*Calculate all homomorphic operations time:{:.2f}s'.format(t3 - t2))
s2c_response = wire_size((srv_answer, z_answer))

targets = client.localize(srv_answer, z_answer)
t4 = time()
print('*Decrypt data to obtain intersection results time:{:.2f}s'.format(t4 - t3))

real_intersection = set(read_dataset(intersection_file))
print('*Intersection recovered correctly: {}'.format(targets == real_intersection))
if targets != real_intersection:
    print('    missed: {}   false positives: {}'.format(
        len(real_intersection - targets), len(targets - real_intersection)))
print('*Client ONLINE computation time {:.2f}s'.format(t2 - t0 + t4 - t3))
print('*Server ONLINE computation time {:.2f}s'.format(t3 - t2))
print('*Communication size:')
print('    ~ Client --> Server:  {:.2f} MB'.format((c2s_oprf + c2s_query) / 2 ** 20))
print('    ~ Server --> Client:  {:.2f} MB'.format((s2c_oprf + s2c_response) / 2 ** 20))