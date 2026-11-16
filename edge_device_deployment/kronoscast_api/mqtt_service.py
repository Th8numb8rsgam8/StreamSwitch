import os
import sys
import json
import time
# import ssl
import subprocess
import uuid
import socket
import threading
from pathlib import Path
# import certifi
# import urllib.parse as urlparse
import paho.mqtt.client as mqtt
from network_manager import NetworkManager
from device_controls import DeviceController

# import pdb

class MQTTService:

    def __init__(self):

        self._SERVICE_CONTROLLER = "/usr/local/bin/service-controller.sh"

        self._mqtt_commands = {
            "STREAMSWITCH_ON": ["sudo", self._SERVICE_CONTROLLER, "start-streamswitch"],
            "STREAMSWITCH_OFF": ["sudo", self._SERVICE_CONTROLLER, "stop-streamswitch"],
            "REBOOT": ["sudo", self._SERVICE_CONTROLLER, "reboot"]
        }
        self._dev_controller = DeviceController()

        # domain = "192.168.1.158"
        self._NODE_HOSTNAME = "nodejs"
        self._NODE_PORT = 3000
        self._MOSQUITTO_HOSTNAME = "mosquitto-broker"
        self._MOSQUITTO_BROKER_PORT = 1883

        self._current_track = {"track": "None", "status": "stopped"}
        self._socket_path = "/tmp/kronos_mpv.sock"

        self._start_ipc_listener()

        subprocess.run(["sudo", self._SERVICE_CONTROLLER, "start-ble"])
        while True: # wait for BLE Service to register device
            is_online = NetworkManager.check_online_status()
            if is_online:
                is_registered = self._check_tailscale_status()
                if is_registered:
                    break
            time.sleep(10)

        time.sleep(5) # safety wait buffer if device is registered from the start
        subprocess.run(["sudo", self._SERVICE_CONTROLLER, "stop-ble"])
        self._initialize_mqtt_client()

    def _start_ipc_listener(self):
        "Listen on a local Unix Domain Socket for track status updates from MPVService"
        if os.path.exists(self._socket_path):
            os.unlink(self._socket_path)

        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(self._socket_path)
        server.listen(1)

        def listen_loop():
            while True:
                try:
                    conn, _ = server.accept()
                    data = conn.recv(1024)
                    if data:
                        self._current_track = json.loads(data.decode('utf-8'))
                        print(f"[IPC Sync] Current track updated: {self._current_track}")
                    conn.close()
                except Exception as e:
                    print(f"IPC listener error: {e}")

        threading.Thread(target=listen_loop, daemon=True).start()

    def _retrieve_mqtt_topics(self):

        import requests
        try:
            response = requests.post(
                f"http://{self._NODE_HOSTNAME}:{self._NODE_PORT}/iot/api/v1/devices/mqtt-request",
                # cert=(CLIENT_CRT, CLIENT_KEY),
                # verify=CRT_PATH,
                json={"hardware_id": self._get_hardware_id()},
                timeout=10
            )

            if response.status_code == 200:
                data = response.json()
                self._TOPIC_SUBSCRIBE = data["mqtt"]["topics"]["commands"]
                self._TOPIC_PUBLISH = data["mqtt"]["topics"]["status"]
                self._TOPIC_TELEMETRY = data["mqtt"]["topics"]["telemetry"]
                # BROKER_URL = urlparse.urlparse(data["mqtt"]["brokerUrl"])
                return True
        except requests.exceptions.ConnectionError as e:
            print(str(e))
        return False

    def _initialize_mqtt_client(self):

        # Create MQTT client instance
        client_id = f"edge_device_{uuid.uuid4().hex}"
        self._client = mqtt.Client(
            client_id=client_id, 
            transport="tcp",
            protocol=mqtt.MQTTv5,
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2
        )

        # client.tls_set(
        #     # ca_certs=certs_dir.joinpath("ca.crt"),
        #     ca_certs=certifi.where(),
        #     certfile=certs_dir.joinpath("client.crt"),
        #     keyfile=certs_dir.joinpath("client.key"),
        #     tls_version=ssl.PROTOCOL_TLS_CLIENT,
        #     cert_reqs=ssl.CERT_REQUIRED
        # )

        try:
            self._client.on_connect = self._on_connect
            self._client.on_message = self._on_message
            self._client.on_disconnect = self._on_disconnect
            self._client.connect(
                self._MOSQUITTO_HOSTNAME, 
                self._MOSQUITTO_BROKER_PORT, 
                keepalive=60)
        except OSError as e:
            print(str(e))
            sys.exit(1)

    def _get_hardware_id(self):
        try:
            with open('/sys/firmware/devicetree/base/serial-number', 'r') as f:
                return f.read().strip("\x00").strip()
        except Exception as e:
            print(f"Error reading hardware ID: {e}")
            return None

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        if rc == 0:
            print("Connected successfully to Mosquitto broker!")
            client.subscribe(self._TOPIC_SUBSCRIBE, qos=1)
            print(f"Subscribed to topic: {self._TOPIC_SUBSCRIBE}")
        else:
            print(f"Failed to connect, return code {rc}")

    def _on_message(self, client, userdata, msg):
        print(f"Received message on [{msg.topic}]: {msg.payload.decode()}")
        command = json.loads(msg.payload.decode())
        subprocess.run(self._mqtt_commands[command["command"]])
        if command["command"] == "STREAMSWITCH_OFF":
            self._dev_controller.run_cec_switch("Content")
    
    def _on_disconnect(self, client, userdata, flags, reason_code, properties=None):
        if reason_code != 0:
            print(f"Unexpected disconnection. Disconnected with result code: {reason_code}")
        else:
            print("Disconnected successfully!")

    def _check_tailscale_status(self):
        "Manages device registration service state based on Tailscale connection status"
        try:
            result = subprocess.run(
                ["tailscale", "status", "--json"], 
                capture_output=True, 
                text=True)

            # Daemon must be running
            if result.returncode == 0:
                data = json.loads(result.stdout)

                # Daemon must be running
                if data.get("BackendState", "") != "Running":
                    return False

                # Check for critical health/auth errors
                health_warnings = data.get("Health", [])
                logged_out_indicators = ["logged out", "login required", "stopped", "expired"]
                for warning in health_warnings:
                    if any(indicator in warning.lower() for indicator in logged_out_indicators):
                        print(f"[Tailscale] Health warning detected: {warning}")
                        return False

                self_node = data.get("Self", {})
                tailscale_ips = self_node.get("TailscaleIPs", [])
                has_valid_ip = any(ip.startswith("100.") for ip in tailscale_ips)

                if has_valid_ip:
                    return True

            return False
        except Exception as e:
            print(f"Tailscale check error: {e}")
            return False


    def run(self):

        while True:
            success = self._retrieve_mqtt_topics()
            if success:
                break
            time.sleep(10)
        self._client.loop_start()

        try:
            while True:

                payload = f'{{"status": "online"}}'
                result = self._client.publish(self._TOPIC_PUBLISH, payload, qos=0)

                # if result.rc == mqtt.MQTT_ERR_SUCCESS:
                #     print(f"Published to {self._TOPIC_PUBLISH}: {payload}")
                # else:
                #     print("Failed to publish message")

                telemetry_payload = {
                    "Current Track": self._current_track["track"]
                }

                operating_temperature = subprocess.run(
                    ["cat", "/sys/class/thermal/thermal_zone0/temp"], 
                    capture_output=True, 
                    text=True)
                if operating_temperature.returncode == 0:
                    telemetry_payload["Temperature"] = operating_temperature.stdout.strip()

                streamswitch_status = subprocess.run(
                    ["systemctl", "is-active", "streamswitch.service"], 
                    capture_output=True, 
                    text=True)

                telemetry_payload["SSNano Service"] = "inactive" if streamswitch_status.returncode == 3 else "active"

                result = self._client.publish(
                    self._TOPIC_TELEMETRY, 
                    json.dumps(telemetry_payload), 
                    qos=0, 
                    retain=True)

                if result.rc == mqtt.MQTT_ERR_SUCCESS:
                    print(f"Published to {self._TOPIC_TELEMETRY}: {telemetry_payload}")
                else:
                    print("Failed to publish message")

                time.sleep(10)

        except KeyboardInterrupt:
            print("Stopping script...")
            self._client.loop_stop()
            self._client.disconnect()
            print("Disconnected safely.")

if __name__ == "__main__":
    mqtt_service = MQTTService()
    mqtt_service.run()
