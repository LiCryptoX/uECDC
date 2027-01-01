"""Online Phase of the DCS: OPRF reply, homomorphic P_i and OKVS.Decode."""
import socket
import pickle
from time import time

from oprf import server_prf_online_parallel, SERVER_OPRF_KEY
from protocol import server_compute, send_msg, recv_msg, wire_size

with open('server_preprocessed.pkl', 'rb') as handle:
    poly_coeffs, linking = pickle.load(handle)

serv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
serv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
serv.bind(('localhost', 4470))
serv.listen(1)
print('DCS waiting for a data cleaning request on port 4470')

conn, addr = serv.accept()
encoded_client_set, _ = recv_msg(conn)
t0 = time()
PRFed_encoded_client_set = server_prf_online_parallel(SERVER_OPRF_KEY, encoded_client_set)
s2c_oprf = send_msg(conn, PRFed_encoded_client_set)
t1 = time()
print('*OPRF phase time:{:.2f}s'.format(t1 - t0))

(context_bytes, enc_query, enc_K), _ = recv_msg(conn)
# exclude the data-independent FHE context (parameters + public key) from the
# reported overhead; count only the data-dependent query ciphertexts
c2s_query = wire_size((enc_query, enc_K))
t2 = time()
print('*Received encrypted query time:{:.2f}s'.format(t2 - t1))

srv_answer, z_answer = server_compute(context_bytes, enc_query, enc_K, poly_coeffs, linking)
t3 = time()
print('*Calculate all homomorphic operations time:{:.2f}s'.format(t3 - t2))

s2c_response = send_msg(conn, (srv_answer, z_answer))
t4 = time()
print('*sending the ciphertext polynomial time:{:.2f}s'.format(t4 - t3))
print('Server ONLINE computation time {:.2f}s'.format(t1 - t0 + t3 - t2))
print('*Communication size:')
print('    ~ Client --> Server:  {:.2f} MB'.format(c2s_query / 2 ** 20))
print('    ~ Server --> Client:  {:.2f} MB'.format((s2c_oprf + s2c_response) / 2 ** 20))

conn.close()
serv.close()