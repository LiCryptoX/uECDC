"""Online Phase of uECDC, shared by the socket version and total_online.py.

Client = SDO, server_compute = DCS. The SDO encrypts the powers of its first
slices (windowing) and every bit of its OKVS row matrix K-bar; the DCS evaluates
P_i and Z-bar_{i,j} = K-bar[j] . L_{i,j} homomorphically (Eq. 13-14).
"""
import numpy as np
import tenseal as ts
import pickle
import zlib

from parameters import (client_set_file, plain_modulus, poly_modulus_degree, coeff_mod_bit_sizes,
                        table_size, alpha, minibin_capacity, base, logB_ell,
                        cuckoo_hash_seeds, slice_number, okvs_size, dummy_msg_client)
from encoding import (read_dataset, netvi_client, vbf_blocks, split_slices, dummy_slices,
                      slice_value_hash)
from cuckoo_hash import Cuckoo, reconstruct_item
from auxiliary_functions import windowing, power_reconstruct
from oprf import (order_of_generator, client_prf_offline, client_prf_online_parallel,
                  CLIENT_BLINDING_KEY)
import okvs


class Client():

    def __init__(self):
        self.private_context = ts.context(ts.SCHEME_TYPE.BFV,
                                          poly_modulus_degree=poly_modulus_degree,
                                          plain_modulus=plain_modulus,
                                          coeff_mod_bit_sizes=coeff_mod_bit_sizes)
        self.public_context = ts.context_from(self.private_context.serialize())
        self.public_context.make_context_public()
        self.blinding_scalar = CLIENT_BLINDING_KEY % order_of_generator

        self.records = read_dataset(client_set_file)
        self.netvi = []
        self.netvi_to_records = {}
        for index, (item, label) in enumerate(self.records):
            for encoded in netvi_client(item, label):
                self.netvi_to_records.setdefault(encoded, set()).add(index)
                self.netvi.append(encoded)

    def get_public_context(self):
        return self.public_context.serialize()

    def oprf_request(self):
        return [client_prf_offline(item, self.blinding_scalar) for item in self.netvi]

    def oprf_finish(self, returned_points):
        key_inverse = pow(CLIENT_BLINDING_KEY, -1, order_of_generator)
        self.oprf_values = client_prf_online_parallel(key_inverse, returned_points)
        self.oprf_to_records = {}
        for encoded, value in zip(self.netvi, self.oprf_values):
            self.oprf_to_records.setdefault(value, set()).update(self.netvi_to_records[encoded])

        self.vbf_link = {}
        blocks = set()
        for value in self.oprf_values:
            pair = vbf_blocks(value)
            self.vbf_link[value] = pair
            blocks.update(pair)

        self.CH = Cuckoo(cuckoo_hash_seeds)
        for block in blocks:
            self.CH.insert(block)
        for i in range(self.CH.number_of_bins):
            if self.CH.data_structure[i] is None:
                self.CH.data_structure[i] = dummy_msg_client

        self.slices = []
        for i in range(table_size):
            if self.CH.hash_index[i] is None:
                self.slices.append(dummy_slices(dummy_msg_client, i, 0, 0, set()))
            else:
                self.slices.append(split_slices(self.CH.data_structure[i]))
        self.first_slices = [slices[0] for slices in self.slices]

    def build_query(self):
        """Return (public context, encrypted windowed powers, encrypted K-bar)."""
        windowed = [windowing(value, minibin_capacity, plain_modulus) for value in self.first_slices]
        enc_query = [[None for j in range(logB_ell)] for i in range(base - 1)]
        for j in range(logB_ell):
            for i in range(base - 1):
                if (i + 1) * base ** j - 1 < minibin_capacity:
                    plain = [window[i][j] for window in windowed]
                    enc_query[i][j] = ts.bfv_vector(self.private_context, plain).serialize()

        rows = np.array([okvs.row_vector(value) for value in self.first_slices], dtype=np.int64)
        enc_K = [ts.bfv_vector(self.private_context, rows[:, p].tolist()).serialize()
                 for p in range(okvs_size)]
        return self.get_public_context(), enc_query, enc_K

    def localize(self, srv_answer, z_answer):
        """Decrypt P_i and Z-bar, apply Eq. 15 and return the target (data, label) pairs."""
        dec_poly = [np.array(ts.bfv_vector_from(self.private_context, ct).decrypt()) % plain_modulus
                    for ct in srv_answer]
        dec_z = [np.array(ts.bfv_vector_from(self.private_context, ct).decrypt()) % plain_modulus
                 for ct in z_answer]

        common_blocks = set()
        width = slice_number - 1
        for i in range(alpha):
            for j in np.nonzero(dec_poly[i] == 0)[0]:
                j = int(j)
                expected = [slice_value_hash(value) for value in self.slices[j][1:]]
                recovered = [int(dec_z[i * width + t][j]) for t in range(width)]
                if recovered != expected or self.CH.hash_index[j] is None:
                    continue
                seed = cuckoo_hash_seeds[self.CH.hash_index[j]]
                common_blocks.add(reconstruct_item(self.CH.data_structure[j], j, seed))

        targets = set()
        for value, pair in self.vbf_link.items():
            if all(block in common_blocks for block in pair):
                targets.update(self.records[index] for index in self.oprf_to_records[value])
        return targets


def server_compute(context_bytes, enc_query_serialized, enc_K_serialized, poly_coeffs, linking):
    """Homomorphic evaluation of the normal polynomials and of OKVS.Decode.

    poly_coeffs is (alpha*(b+1), m) and linking is (alpha, s-1, R, m), both
    contiguous, so each row is one plaintext. Operates on the C++ tensors
    directly: BFVVector.mul(list) routes the plaintext through PlainTensor,
    which converts list -> ndarray -> list -> C++ vector, and that marshalling
    costs more than the BFV multiplication itself.
    """
    context = ts.context_from(context_bytes)
    received = [[None for j in range(logB_ell)] for i in range(base - 1)]
    all_powers = [None for i in range(minibin_capacity)]
    for i in range(base - 1):
        for j in range(logB_ell):
            if (i + 1) * base ** j - 1 < minibin_capacity:
                power = ts.bfv_vector_from(context, enc_query_serialized[i][j]).data
                received[i][j] = power
                all_powers[(i + 1) * base ** j - 1] = power
    for k in range(minibin_capacity):
        if all_powers[k] is None:
            all_powers[k] = power_reconstruct(received, k + 1)
    all_powers = all_powers[::-1]

    coefficients = poly_coeffs.tolist()
    srv_answer = []
    for i in range(alpha):
        accumulator = all_powers[0].copy()
        for j in range(1, minibin_capacity):
            accumulator.add_(all_powers[j].mul_plain(coefficients[(minibin_capacity + 1) * i + j]))
        accumulator.add_plain_(coefficients[(minibin_capacity + 1) * i + minibin_capacity])
        srv_answer.append(ts.BFVVector(data=accumulator).serialize())

    enc_K = [ts.bfv_vector_from(context, data).data for data in enc_K_serialized]
    z_answer = []
    for i in range(alpha):
        for t in range(slice_number - 1):
            accumulator = None
            for p, column in enumerate(linking[i, t]):
                term = enc_K[p].mul_plain(column.tolist())
                accumulator = term if accumulator is None else accumulator.add_(term)
            z_answer.append(ts.BFVVector(data=accumulator).serialize())
    return srv_answer, z_answer


def wire_size(payload):
    return len(zlib.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)))


def send_msg(conn, payload):
    data = zlib.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    conn.sendall(str(len(data)).ljust(10).encode())
    conn.sendall(data)
    return len(data)


def recv_msg(conn):
    header = b''
    while len(header) < 10:
        chunk = conn.recv(10 - len(header))
        if not chunk:
            raise ConnectionError('connection closed while reading a message header')
        header += chunk
    length = int(header.decode().strip())
    data = b''
    while len(data) < length:
        chunk = conn.recv(65536)
        if not chunk:
            raise ConnectionError('connection closed while reading a message body')
        data += chunk
    return pickle.loads(zlib.decompress(data)), length