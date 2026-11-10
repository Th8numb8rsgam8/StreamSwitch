import os
from pathlib import Path
from datetime import datetime, timezone
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.serialization import load_pem_private_key

import pdb

class mTLSCredentialsManager:
    
    def __init__(self, certs_dir):
        self._certs_dir = certs_dir
        self._generate_private_key()

    def _generate_private_key(self):

        key_path = self._certs_dir.joinpath("client.key")
        if not key_path.exists():

            self._private_key = ec.generate_private_key(ec.SECP256R1())

            with open(key_path, "wb") as f:
                f.write(self._private_key.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.PKCS8,
                    encryption_algorithm=serialization.NoEncryption()
                ))

            os.chmod(key_path, 0o600)
        else:
            with open(key_path, "rb") as f:
                self._private_key = load_pem_private_key(f.read(), password=None)

    def generate_device_csr(self):

        with open('/sys/firmware/devicetree/base/serial-number', 'r') as f:
            hardware_id = f.read().strip("\x00").strip()

        csr = x509.CertificateSigningRequestBuilder().subject_name(x509.Name(
            [
                x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
                x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, "State"),
                x509.NameAttribute(NameOID.LOCALITY_NAME, "City"),
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, "MyOrg"),
                x509.NameAttribute(NameOID.ORGANIZATIONAL_UNIT_NAME, "Devices"),
                x509.NameAttribute(NameOID.COMMON_NAME, f"{hardware_id}"),
            ]
        )).sign(self._private_key, hashes.SHA256())

        csr_pem = csr.public_bytes(serialization.Encoding.PEM)
        return csr_pem

    def check_and_renew_certificate(self, window_days=7):

        cert_path = self._certs_dir.joinpath("client.crt")
        if not cert_path.exists():
            print("No certificate found. Triggering first-time bootstrap...")
            csr_pem = self.generate_device_csr()
            return csr_pem

        with open(cert_path, "rb") as f:
            cert_data = f.read()

        certificate = x509.load_pem_x509_certificate(cert_data)

        expiration_date = certificate.not_valid_after_utc
        current_time = datetime.now(timezone.utc)
        time_remaining = expiration_date - current_time

        print(f"Certificate expires on: {expiration_date}")
        print(f"Time remaining: {time_remaining.days} days")

        if time_remaining.days < window_days:
            print("Certificate is expiring soon! Reusing existing key to request a new one.")
            
            new_csr = x509.CertificateSigningRequestBuilder().subject_name(
                certificate.subject
            ).sign(self._private_key, certificate.signature_algorithm_id)

            csr_pem = new_csr.public_bytes(serialization.Encoding.PEM)
            print("New CSR generated and submitted automatically.")
            return csr_pem

        else:
            print("Certificate is healthy. No action needed.")
            return None
    
    def retrieve_device_id(self):

        cert_path = self._certs_dir.joinpath("client.crt")
        with open(cert_path, "rb") as f:
            cert_data = f.read()

        certificate = x509.load_pem_x509_certificate(cert_data)
        for attribute in certificate.subject:
            if attribute.oid == x509.NameOID.COMMON_NAME:
                return attribute.value

        return None

if __name__ == "__main__":
    certs_dir = Path("certs").resolve()
    credentials_mgr = mTLSCredentialsManager(certs_dir)
    # csr_pem = credentials_mgr.check_and_renew_certificate()
    device_id = credentials_mgr.retrieve_device_id()
    pdb.set_trace()
