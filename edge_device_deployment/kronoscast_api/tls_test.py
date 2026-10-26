import os
from pathlib import Path
import requests
import paho.mqtt.client as mqtt

import pdb

CRT_PATH = "certs/ca.crt"
CSR_PATH = "certs/client.csr"
KEY_PATH = "certs/client.key"
CLIENT_CRT = "certs/client.crt"

with open(CSR_PATH, "r") as f:
    csr_data = f.read()

URL = "https://situation-rephrase-cusp.ngrok-free.dev/api/v1/devices/register"
mtls_URL = "https://192.168.1.158:8443/api/v1/devices/telemetry"

# response = requests.post(URL, json={"csr": csr_data})
response = requests.post(mtls_URL, cert=(CLIENT_CRT, KEY_PATH), verify=CRT_PATH)
