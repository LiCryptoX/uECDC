# uECDC — unbalanced Efficient Collaborative Data Cleaning

A Python + C implementation of the **uECDC** protocol, which lets two parties
*filter out misclassified data* without revealing their inputs:

* a **server** (DCS) holding a large labelled database `X`, `|X| = I`;
* a **client** (SDO) holding a small labelled database `Y`, `|Y| = J`, `J ≪ I`.

The client learns exactly those `(item, label)` pairs of its own whose item is
present on the server **with a different label**, and nothing else. The server
learns nothing. The protocol is unbalanced: the client's query and the
client → server communication depend on `J` and `ℓ`, not on `I` (§7 measures
this).

Only Linux is supported.

---

## 1. Install

```shell
pip install -r requirements.txt          # fastecdsa, gmpy2, numpy, tenseal, mmh3
gcc -O2 -shared -fPIC -o p192.so p192.c  # P-192 scalar multiplication kernel
```

## 2. Quick start (no sockets)

```shell
python3 set_gen.py          # writes server_set.csv / client_set.csv / intersection.csv
python3 server_offline.py   # DCS preparation, writes server_preprocessed.pkl
python3 total_online.py     # whole online phase in one process, prints costs
```

`total_online.py` runs both parties in one process and is the fastest way to
check correctness and read off the cost figures. It prints
`Intersection recovered correctly: True` when the recovered set equals
`intersection.csv` exactly.

## 3. Socket version

```shell
python3 set_gen.py
python3 server_offline.py
python3 server_online.py    # start first, listens for the client
python3 client_online.py
```

## 4. Public machine-learning datasets

1. [MNIST](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)
2. [diabetes-clinical-dataset](https://www.kaggle.com/datasets/ziya07/diabetes-clinical-dataset100k-rows)
