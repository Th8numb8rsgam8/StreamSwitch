import os
import sys
import json
import uuid
import time
import subprocess
import jwt
import threading
from pathlib import Path
from gi.repository import GLib
from bluezero import localGATT, GATT, advertisement
from network_manager import NetworkManager
# from tls_credentials_manager import mTLSCredentialsManager


class ProvisioningStore:
    SSID = None
    PASSWORD = None
    JWT = ''
    JWT_COMPLETE = False
    STATUS = "WAITING"
    IS_PROVISIONING = False

store = ProvisioningStore()

class HardwareRegistration:

    SERVICE_CONTROLLER = "/usr/local/bin/service-controller.sh"

    status_char = None
    # certs_dir = Path("certs").resolve()

    @classmethod
    def status_notify_cb(cls, notifying, characteristic):
        print(f"[BLE] Central notification state toggled: notifying={notifying}")
        cls.status_char = characteristic

    @classmethod
    def update_status(cls, new_status):
        store.STATUS = new_status
        print(f"[BLE Notify] Updating status to: {new_status}")

        byte_values = list(new_status.encode('utf-8'))
        cls.status_char.set_value(byte_values)
    
    @classmethod
    def get_hostname(cls):
        try:
            with open('/etc/hostname', 'r') as f:
                return f.read().strip()
        except Exception as e:
            print(f"Error reading hostname: {e}")
            return None

    @classmethod
    def get_hardware_id(cls):
        try:
            with open('/sys/firmware/devicetree/base/serial-number', 'r') as f:
                return f.read().strip("\x00").strip()
        except Exception as e:
            print(f"Error reading hardware ID: {e}")
            return None

    @staticmethod
    def write_ssid(value, options):
        store.SSID = bytes(value).decode('utf-8').strip()
        print(f"[BLE] Received SSID: {store.SSID}")
        HardwareRegistration.check_and_start_provisioning()

    @staticmethod
    def write_password(value, options):
        store.PASSWORD = bytes(value).decode('utf-8').strip()
        print(f"[BLE] Received Wi-Fi Password: {store.PASSWORD}")
        HardwareRegistration.check_and_start_provisioning()

    @staticmethod
    def write_jwt(value, options):
        chunk = bytes(value).decode('utf-8')

        if chunk == "__EOF__":
            store.JWT_COMPLETE = True
            print("RECEIVED JWT EOF")
            HardwareRegistration.check_and_start_provisioning()
            return

        store.JWT += chunk
        print(f"[BLE] Received JWT chunk (total length: {len(store.JWT)})")

    @staticmethod
    def read_status(options):
        return list(store.STATUS.encode('utf-8'))

    @classmethod
    def check_and_start_provisioning(cls):
        if store.SSID and store.PASSWORD and store.JWT and store.JWT_COMPLETE:
            if not store.IS_PROVISIONING:
                store.IS_PROVISIONING = True
                thread = threading.Thread(target=cls._run_provisioning_flow, daemon=True)
                thread.start()

    @classmethod
    def save_client_certificate(cls, response_data):
        
        data = response_data.json()
        cert_path = cls.certs_dir.joinpath("client.crt")
        with open(cert_path, "w") as f:
            f.write(data["signed_certificate"])

        os.chmod(cert_path, 0o600)
        print("Signed Client TLS certificate saved securely.")

    @classmethod
    def connect_to_private_network(cls, response_data):

        data = response_data.json()
        result = subprocess.run([
            "sudo",
            cls.SERVICE_CONTROLLER,
            "tailscale-login",
            data["login_server"],
            data["preauth_key"],
            f"{cls.get_hostname()}-{cls.get_hardware_id()}"
        ], timeout=20)

    @classmethod
    def _run_provisioning_flow(cls):
        print("[Provisioner] Starting async provisioning worker thread...")
        backend_url = None
        try:
            payload = jwt.decode(store.JWT, options={"verify_signature": False})
            if 'backendUrl' in payload:
                backend_url = payload["backendUrl"]
                print(f"[Provisioner] Target Backend URL: {backend_url}")
            else:
                raise Exception("backendUrl missing from JWT")

        except Exception as e:
            print(f"[Provisioner] Invalid JWT payload: {e}")
            cls.update_status("ERROR_INVALID_JWT")
            store.IS_PROVISIONING = False
            return

        cls.update_status("CONNECTING_DEVICE_TO_WIFI")
        print(f"[Provisioner] Atempting connection to Wi-Fi SSID: {store.SSID}...")
        already_online = NetworkManager.check_online_status()
        if not already_online:
            success = NetworkManager.connect_new_wifi_securely(store.SSID, store.PASSWORD)
            if success:
                time.sleep(5) # wait for connection before checking
                cls.update_status("VERIFYING_CONNECTION")
                if NetworkManager.check_online_status():
                    cls.update_status("DEVICE_ONLINE")
                    print("Network connection verified")
                else:
                    cls.update_status("ERROR_WIFI_CONNECTION_FAILED")
                    NetworkManager.delete_connection(store.SSID)
                    store.IS_PROVISIONING = False
                    return

        print("[Provisioner] Internet access is established!")
        hardware_id = cls.get_hardware_id()

        # credentials_mgr = mTLSCredentialsManager(cls.certs_dir)
        # csr_pem = credentials_mgr.generate_device_csr()

        headers = {
            "Authorization": f"Bearer {store.JWT}",
            "Content-Type": "application/json"
        }

        payload = {
            "hardware_id": hardware_id,
            # "csr": csr_pem.decode('utf-8')
        }

        cls.update_status("REGISTERING_DEVICE_WITH_BACKEND")
        print(f"[Provisioner] Sending HTTPS POST to {backend_url}.")
        import requests
        try:
            response = requests.post(
                backend_url,
                json=payload, 
                headers=headers, 
                timeout=10
            )
            if response.status_code in (200, 201):
                print("[Provisioner] Hardware registration successful!")
                # cls.save_client_certificate(response)
                cls.connect_to_private_network(response)
                cls.update_status("SUCCESS")
            else:
                print(f"[Provisioner] Backend rejected registration: {response.status_code} {response.text}")
                cls.update_status(f"ERROR_BACKEND_{response.text}")
                NetworkManager.delete_connection(store.SSID)
        except Exception as e:
            print(f"[Provisioner] HTTPS request error: {e}")
            cls.update_status("ERROR_HTTP_FAILED")
            NetworkManager.delete_connection(store.SSID)
        finally:
            store.IS_PROVISIONING = False


class BluetoothService:

    def __init__(self, check_interval=120):

        self._check_interval = check_interval

        # Configure BLE GATT Service
        check_bluetooth_mac_addr = subprocess.run(
            "bluetoothctl list | awk '{print $2}'", 
            shell=True, 
            capture_output=True, 
            text=True
        )

        if check_bluetooth_mac_addr.returncode != 0 or not check_bluetooth_mac_addr.stdout.strip():
            print("No MAC Address found for Bluetooth adapter")
            sys.exit(1)

        bluetooth_mac_addr = check_bluetooth_mac_addr.stdout.strip()

        service_config_dir = os.environ.get("SERVICE_CONFIG_DIR")
        if service_config_dir:
            print("SERVICE CONFIG DIR")
            with open(Path(service_config_dir).joinpath("bluetooth_uuids.json")) as f:
                bluetooth_uuids = json.load(f)
        else:
            if "__compiled__" in globals():
                with open(Path(sys.argv[0]).parent.parent.joinpath("bluetooth_uuids.json")) as f:
                    bluetooth_uuids = json.load(f)
            else:
                with open("bluetooth_uuids.json") as f:
                    bluetooth_uuids = json.load(f)

        service_uuid = bluetooth_uuids["service_uuid"]
        characteristics = bluetooth_uuids["characteristics"]

        self._bluetooth_mac_addr = bluetooth_mac_addr
        self._service_uuid = service_uuid

        self._app = localGATT.Application()
        self._service = localGATT.Service(1, self._service_uuid, primary=True)
        self._is_ble_active = False

        self._ssid_char = localGATT.Characteristic(
            1, 1, 
            characteristics["SSID_CHAR_UUID"]["uuid"], 
            [], False, 
            characteristics["SSID_CHAR_UUID"]["properties"])
        self._ssid_char.write_callback = HardwareRegistration.write_ssid

        self._pass_char = localGATT.Characteristic(
            1, 2, 
            characteristics["PASS_CHAR_UUID"]["uuid"], 
            [], False, 
            characteristics["PASS_CHAR_UUID"]["properties"])
        self._pass_char.write_callback = HardwareRegistration.write_password

        self._jwt_char = localGATT.Characteristic(
            1, 3, 
            characteristics["JWT_CHAR_UUID"]["uuid"],
            [], False, 
            characteristics["JWT_CHAR_UUID"]["properties"])
        self._jwt_char.write_callback = HardwareRegistration.write_jwt

        self._status_char = localGATT.Characteristic(
            1, 4, 
            characteristics["STATUS_CHAR_UUID"]["uuid"], 
            list(b'WAITING'), True, 
            characteristics["STATUS_CHAR_UUID"]["properties"])
        self._status_char.read_callback = HardwareRegistration.read_status

        HardwareRegistration.status_char = self._status_char

        self._app.add_managed_object(self._service)
        self._app.add_managed_object(self._ssid_char)
        self._app.add_managed_object(self._pass_char)
        self._app.add_managed_object(self._jwt_char)
        self._app.add_managed_object(self._status_char)

        self._ble_advert = advertisement.Advertisement(1, 'peripheral')
        self._ble_advert.local_name = 'Pi-Provisioner'
        self._ble_advert.service_UUIDs = [self._service_uuid]

        self._srv_mngr = GATT.GattManager(adapter_addr=self._bluetooth_mac_addr)
        self._ad_mngr = advertisement.AdvertisingManager(adapter_addr=self._bluetooth_mac_addr)

    def start_ble_service(self):

        if self._is_ble_active:
            return

        print("Starting BLE GATT Provisioning Server...")
        self._srv_mngr.register_application(self._app, {})
        self._ad_mngr.register_advertisement(self._ble_advert, {})
        self._is_ble_active = True

    def stop_ble_service(self):

        if not self._is_ble_active:
            return

        self._srv_mngr.unregister_application(self._app)
        self._ad_mngr.unregister_advertisement(self._ble_advert)
        self._is_ble_active = False


    def check_network_connectivity(self):

        if NetworkManager.check_online_status():
            current_ssid = NetworkManager.get_current_wifi_ssid()
            print(f"Already connected to {current_ssid}")
            if self._is_ble_active:
                self.stop_ble_service()
        else: # device is offline
            available_profiles = NetworkManager.get_connectable_profiles()
            num_profiles = len(available_profiles)
            if num_profiles > 0:
                for profile in available_profiles:
                    if NetworkManager.connect_existing_profile(profile):
                        if NetworkManager.check_online_status():
                            print(f"Connected to existing profile {profile} and network connection verified.")
                            if self._is_ble_active:
                                self.stop_ble_service()
                            break
                    else:
                        num_profiles -= 1

            if num_profiles == 0:
                print("No known saved profiles are currently in range.")
                if not self._is_ble_active:
                    self.start_ble_service()

        return True

    def run(self):

        # self.check_network_connectivity()
        # GLib.timeout_add_seconds(self._check_interval, self.check_network_connectivity)
        self.start_ble_service()
        self.loop = GLib.MainLoop()
        try:
            self.loop.run()
        except KeyboardInterrupt:
            self.stop_ble_service()
            if self.loop.is_running():
                self.loop.quit()


if __name__ == '__main__':

    bluetooth_service = BluetoothService()
    bluetooth_service.run()
