We implemented in Python and c++ a **unbalanced Efficient Collaborative Data Cleaning (uECDC)** protocol, a functionality that allows two parties to *filter out badly classified,misclassified data* . In our setup, these parties are:
​
* a *server* having a large database
* a *client* who would like to *privately* query the database.
​
## How to run
Our implemention is based on [PSI](https://github.com/bit-ml/Private-Set-Intersection); the OKVS
follows Fig. "Oblivious key-value stores" of the paper and is implemented in Python.
This project only supports Linux systems.<br>
 Below is a demonstration of how to run this project on Ubuntu systems.
### 1. Install Python library
```shell
pip install -r requirements.txt
```
### 2. OKVS
The OKVS  is implemented in `okvs.py` over Z_t, so that
`Decode` is the inner product `row(k) . L mod t` evaluated homomorphically with BFV.Add and
BFV.Multiply-Plain. The C++ `rrokvs` binding (Baxos over GF(2^128)) is no longer used: its
decode is a XOR, which does not match the homomorphic decoding of the paper.
### 3. Run Project
```shell
python3 set_gen.py
python3 server_offline.py
python3 server_online.py
python3 client_online.py
```
#### 3.1 Concisely Run Project
```shell
python3 set_gen.py
python3 server_offline.py
python3 total_online.py
```
`set_gen.py` writes `server_set.csv` / `client_set.csv` / `intersection.csv`; set
`dataset = 'random'` in `parameters.py` to use them, or `dataset = 'diabetes'` / `'mnist'`
for the files under `datasets/`. `server_online.py` must be started before `client_online.py`.
### 4.Example of running results
Here is a screenshot showing the running results of the project.
<br>
![](/picture/server_offline.png "server_offline")
<br>
![](/picture/server_online.png "server_online")
<br>
![](/picture/client_online.png "client_online")
### 5.Performing data cleaning on publicly available machine learning datasets
We will convert the open-source dataset files into a format that we can use through trans_machinelearning_dataset.py file. The metadata set files are too large to upload to the repository. If needed, please download the original data files from the link
<br>
1.[MNIST](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)
<br>
2.[diabetes-clinical-dataset](https://www.kaggle.com/datasets/ziya07/diabetes-clinical-dataset100k-rows)