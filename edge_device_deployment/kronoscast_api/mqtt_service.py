import os
import sys
import json
import time
import signal
# import ssl
import subprocess
import uuid
import socket
import threading
from pathlib import Path
# import certifi
# import urllib.parse as urlparse
import paho.mqtt.client as mqtt
from paho.mqtt.properties import Properties
from paho.mqtt.packettypes import PacketTypes
from network_manager import NetworkManager
from device_controls import DeviceController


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
        self._running = True
        self._client = None

        self._start_ipc_listener()

        self._run_ble_service()

        while not self._retrieve_mqtt_topics():
            print("[MQTT] Retrying topic retrieval in 10s...")
            time.sleep(10)

        self._initialize_mqtt_client()

    def _run_ble_service(self):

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
                self._MQTT_USERNAME = data["mqtt"]["username"]
                self._MQTT_PASSWORD = data["mqtt"]["password"]
                # BROKER_URL = urlparse.urlparse(data["mqtt"]["brokerUrl"])
                return True
        except requests.exceptions.ConnectionError as e:
            print(str(e))
        except requests.exceptions.ReadTimeout as e:
            print(str(e))
        return False

    def _initialize_mqtt_client(self):

        # Create MQTT client instance
        hw_id = self._get_hardware_id() or uuid.uuid4().hex
        client_id = f"edge_device_{hw_id}"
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

        will_props = Properties(PacketTypes.WILLMESSAGE)
        will_props.WillDelayInterval = 5

        lwt_payload = json.dumps({
            "status": "offline",
            "reason": "unexpected_disconnect"
        })

        self._client.will_set(
            topic=self._TOPIC_PUBLISH,
            payload=lwt_payload,
            qos=1,
            retain=True,
            properties=will_props
        )

        self._client.username_pw_set(self._MQTT_USERNAME, self._MQTT_PASSWORD)

        try:
            self._client.on_connect = self._on_connect
            self._client.on_message = self._on_message
            self._client.on_disconnect = self._on_disconnect

            # Keep alive 15s -> Mosquitto fires LWT after ~22.5s of silence + 5s WillDelayInterval
            self._client.connect(
                self._MOSQUITTO_HOSTNAME, 
                self._MOSQUITTO_BROKER_PORT, 
                keepalive=15
            )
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

            online_payload = json.dumps({"status": "online"})
            client.publish(self._TOPIC_PUBLISH, online_payload, qos=1, retain=True)
        else:
            print(f"Failed to connect, return code {rc}")

    def _on_message(self, client, userdata, msg):
        print(f"Received message on [{msg.topic}]: {msg.payload.decode()}")
        command = json.loads(msg.payload.decode())
        subprocess.run(self._mqtt_commands[command["command"]])
        if command["command"] == "STREAMSWITCH_OFF":
            self._dev_controller.run_cec_switch("CONTENT")
    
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

    def shutdown(self):

        if not self._running:
            return
        self._running = False
        print("Stopping MQTT service...")

        if self._client and self._client.is_connected():
            offline_payload = json.dumps({
                "status": "offline",
                "reason": "graceful_shutdown"
            })
            info = self._client.publish(self._TOPIC_PUBLISH, offline_payload, qos=1, retain=True)
            info.wait_for_publish(timeout=2.0)
            self._client.loop_stop()
            self._client.disconnect()

        print("Disconnected safely")

    def run(self):

        self._client.loop_start()

        failed_publish_count = 0
        while self._running:

            telemetry_payload = {
                "Current Track": self._current_track["track"],
                "Track Status": self._current_track["status"]
            }
            print(self._current_track)

            try:
                with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
                    telemetry_payload["Temperature"] = f.read().strip()
            except OSError:
                pass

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
                failed_publish_count = 0
            else:
                print("Failed to publish message")
                failed_publish_count += 1
                if failed_publish_count > 5:
                    self.shutdown()

            for _ in range(10):
                if not self._running:
                    break
                time.sleep(1)

if __name__ == "__main__":

    mqtt_service = MQTTService()

    def handle_sigterm(signum, frame):
        mqtt_service.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_sigterm)
    signal.signal(signal.SIGINT, handle_sigterm)

    try:
        mqtt_service.run()
    except KeyboardInterrupt:
        mqtt_service.shutdown()
    finally:
        sys.exit(0)
