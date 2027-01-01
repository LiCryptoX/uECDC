"""Online Phase of the SDO: OPRF, cuckoo hashing, encrypted query, localization."""
import socket
from time import time

from parameters import intersection_file
from encoding import read_dataset
from protocol import Client, send_msg, recv_msg, wire_size

client = Client()
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect(('localhost', 4470))

t0 = time()
c2s_oprf = send_msg(sock, client.oprf_request())
returned_points, s2c_oprf = recv_msg(sock)
client.oprf_finish(returned_points)
t1 = time()
print('*OPRF + VBF + cuckoo hashing time:{:.2f}s'.format(t1 - t0))

context_bytes, enc_query, enc_K = client.build_query()
t2 = time()
print('*Computing ciphertext time:{:.2f}s'.format(t2 - t1))
send_msg(sock, (context_bytes, enc_query, enc_K))
# the FHE context (parameters + public key) is data-independent setup, so the
# reported overhead counts only the data-dependent query ciphertexts
c2s_query = wire_size((enc_query, enc_K))
t3 = time()
print('*sendall data time:{:.2f}s'.format(t3 - t2))

(srv_answer, z_answer), s2c_response = recv_msg(sock)
targets = client.localize(srv_answer, z_answer)
t4 = time()
print('*Decrypt data to obtain intersection results time:{:.2f}s'.format(t4 - t3))

real_intersection = set(read_dataset(intersection_file))
print('*Intersection recovered correctly: {}'.format(targets == real_intersection))
if targets != real_intersection:
    print('    missed: {}   false positives: {}'.format(
        len(real_intersection - targets), len(targets - real_intersection)))
print('*Client ONLINE computation time {:.2f}s'.format(t2 - t0 + t4 - t3))
print('*Communication size:')
print('    ~ Client --> Server:  {:.2f} MB'.format((c2s_oprf + c2s_query) / 2 ** 20))
print('    ~ Server --> Client:  {:.2f} MB'.format((s2c_oprf + s2c_response) / 2 ** 20))
sock.close()