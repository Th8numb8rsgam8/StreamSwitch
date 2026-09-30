import os
import sys
import json
import uuid
import subprocess
import requests
import jwt
import threading
from gi.repository import GLib
# from bluezero import peripheral
from bluezero import localGATT, GATT, advertisement

import pdb

# os.environ["GI_TYPELIB_PATH"] = "/usr/lib/aarch64-linux-gnu/girepository-1.0"

SERVICE_UUID = 'fb276586-c61e-4661-82f0-1103de595d24'
SSID_CHAR_UUID = 'dec7d35a-b792-407c-90c9-23ef450fa12e'
PASS_CHAR_UUID = '4f288931-5c70-4dae-8a7d-0a9114c5a5d3'
JWT_CHAR_UUID = 'bbdbee0a-d16f-4f92-a46d-27b86ec71884'
STATUS_CHAR_UUID = 'aec78c7c-4833-416b-b960-8db0f3e843e7'

class ProvisioningStore:
    SSID = None
    PASSWORD = None
    JWT = ''
    JWT_COMPLETE = False
    STATUS = "WAITING"
    IS_PROVISIONING = False

store = ProvisioningStore()

class HardwareRegistration:
    status_char = None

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
        print(f"[BLE] Emitted notification payload: {byte_values}")
    
    @classmethod
    def get_hardware_id(cls):
        try:
            with open('/proc/cpuinfo', 'r') as f:
                for line in f:
                    if line.startswith('Serial'):
                        return line.split(':')[1].strip()
        except Exception:
            pass

        # Fallback to system UUID
        return str(uuid.getnode())

    @staticmethod
    def write_ssid(value, options):
        store.SSID = bytes(value).decode('utf-8').strip()
        print(f"[BLE] Received SSID: {store.SSID}")
        # HardwareRegistration.check_and_trigger()
        # HardwareRegistration.attempt_provisioning()
        HardwareRegistration.check_and_start_provisioning()

    @staticmethod
    def write_password(value, options):
        store.PASSWORD = bytes(value).decode('utf-8').strip()
        print(f"[BLE] Received Wi-Fi Password: {store.PASSWORD}")
        # HardwareRegistration.check_and_trigger()
        # HardwareRegistration.attempt_provisioning()
        HardwareRegistration.check_and_start_provisioning()

    @staticmethod
    def write_jwt(value, options):
        chunk = bytes(value).decode('utf-8')

        if chunk == "__EOF__":
            store.JWT_COMPLETE = True
            print("RECEIVED JWT EOF")
            HardwareRegistration.check_and_start_provisioning()
            # HardwareRegistration.check_and_trigger()
            # HardwareRegistration.attempt_provisioning()
            return

        store.JWT += chunk
        print(f"[BLE] Received JWT chunk (total length: {len(store.JWT)})")
        # HardwareRegistration.attempt_provisioning()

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

    # @staticmethod
    # def check_and_trigger():
    #     if store.SSID and store.PASSWORD and store.JWT and store.JWT_COMPLETE:
    #         threading.Thread(target=HardwareRegistration.attempt_provisioning, daemon=True).start()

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
                # print(f"[Provisioner] No 'backendUrl' found in JWT.")
                # HardwareRegistration.update_status("ERROR_INVALID_JWT")
                # return
        except Exception as e:
            print(f"[Provisioner] Invalid JWT payload: {e}")
            cls.update_status("ERROR_INVALID_JWT")
            store.IS_PROVISIONING = False
            # HardwareRegistration.update_status("ERROR_INVALID_JWT")
            return

        cls.update_status("CONNECTING_WIFI")
        # HardwareRegistration.update_status("CONNECTING_WIFI")
        # print(f"[Provisioner] Atempting connection to Wi-Fi SSID: {store.SSID}...")

        connect_wifi_cmd = [
            "sudo", 
            "nmcli", 
            "dev", 
            "wifi", 
            "connect", 
            store.SSID,
            "password", 
            store.PASSWORD
        ]
        res = subprocess.run(connect_wifi_cmd, capture_output=True, text=True)
            
        if res.returncode != 0:
            print(f"[Provisioner] Wi-Fi connection failed: {res.stderr}")
            cls.update_status("ERROR_WIFI_FAILED")
            store.IS_PROVISIONING = False
            return

        # print("[Provisioner] Wi-Fi connected! Verifying connection...")
        cls.update_status("VERIFYING_NETWORK")

        ping = subprocess.run(["ping", "-c", "3", "8.8.8.8"], capture_output=True, text=True)
        if ping.returncode != 0:
            print("[Provisioner] No internet connection.")
            cls.update_status("ERROR_NO_INTERNET")
            return

        print("[Provisioner] Internet access is established!")
        cls.update_status("REGISTERING_BACKEND")
        hardware_id = cls.get_hardware_id()

        headers = {
            "Authorization": f"Bearer {store.JWT}",
            "Content-Type": "application/json"
        }

        payload = {
            "hardware_id": hardware_id,
        }

        print(f"[Provisioner] Sending HTTPS POST to {backend_url} with Hardware ID: {hardware_id}")
        try:
            response = requests.post(
                backend_url,
                json=payload, 
                headers=headers, 
                timeout=10
            )
            pdb.set_trace()
            if response.status_code in (200, 201):
                print("[Provisioner] Hardware registration successful!")
                cls.update_status("SUCCESS")
            else:
                print(f"[Provisioner] Backend rejected registration: {response.status_code} {response.text}")
                cls.update_status(f"ERROR_BACKEND_{response.status_code}")
        except Exception as e:
            print(f"[Provisioner] HTTPS request error: {e}")
            cls.update_status("ERROR_HTTP_FAILED")
        finally:
            store.IS_PROVISIONING = False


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
# app = peripheral.Peripheral(adapter_address=bluetooth_mac_addr, local_name='Pi-Provisioner')
# app.add_service(srv_id=1, uuid=SERVICE_UUID, primary=True)
# 
# app.add_characteristic(
#     srv_id=1, chr_id=1, uuid=SSID_CHAR_UUID,
#     value=[], notifying=False, flags=['write'],
#     write_callback=HardwareRegistration.write_ssid
# )
# 
# app.add_characteristic(
#     srv_id=1, chr_id=2, uuid=PASS_CHAR_UUID,
#     value=[], notifying=False, flags=['write'],
#     write_callback=HardwareRegistration.write_password
# )
# 
# app.add_characteristic(
#     srv_id=1, chr_id=3, uuid=JWT_CHAR_UUID,
#     value=[], notifying=False, flags=['write'],
#     write_callback=HardwareRegistration.write_jwt
# )
# 
# app.add_characteristic(
#     srv_id=1, 
#     chr_id=4, 
#     uuid=STATUS_CHAR_UUID,
#     value=list(b'WAITING'), 
#     notifying=True, 
#     flags=['read', 'notify'],
#     read_callback=HardwareRegistration.read_status,
#     notify_callback=HardwareRegistration.status_notify_cb # Required for BlueZ D-Bus signal dispatch
# )


if __name__ == '__main__':

    # print("Starting BLE GATT Provisioning Server...")
    # app.publish()

    app = localGATT.Application()
    service = localGATT.Service(1, SERVICE_UUID, primary=True)

    ssid_char = localGATT.Characteristic(1, 1, SSID_CHAR_UUID, [], False, ['write'])
    ssid_char.write_callback = HardwareRegistration.write_ssid

    pass_char = localGATT.Characteristic(1, 2, PASS_CHAR_UUID, [], False, ['write'])
    pass_char.write_callback = HardwareRegistration.write_password

    jwt_char = localGATT.Characteristic(1, 3, JWT_CHAR_UUID, [], False, ['write'])
    jwt_char.write_callback = HardwareRegistration.write_jwt

    status_char = localGATT.Characteristic(1, 4, STATUS_CHAR_UUID, list(b'WAITING'), True, ['read', 'notify'])
    status_char.read_callback = HardwareRegistration.read_status

    HardwareRegistration.status_char = status_char
    
    app.add_managed_object(service)
    app.add_managed_object(ssid_char)
    app.add_managed_object(pass_char)
    app.add_managed_object(jwt_char)
    app.add_managed_object(status_char)

    print("Starting BLE GATT Provisioning Server...")
    srv_mng = GATT.GattManager(adapter_addr=bluetooth_mac_addr)
    srv_mng.register_application(app, {})

    ble_advert = advertisement.Advertisement(1, 'peripheral')
    ble_advert.local_name = 'Pi-Provisioner'
    ble_advert.service_UUIDs = [SERVICE_UUID]

    ad_manager = advertisement.AdvertisingManager(adapter_addr=bluetooth_mac_addr)
    ad_manager.register_advertisement(ble_advert, {})

    loop = GLib.MainLoop()
    try:
        loop.run()
    except KeyboardInterrupt:
        loop.quit()
