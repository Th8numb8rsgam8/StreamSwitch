import os
import subprocess
import uuid
from pathlib import Path
import time
import json
import requests
import urllib.parse as urlparse
import paho.mqtt.client as mqtt

import pdb

certs_dir = Path(os.getcwd()).joinpath("certs")
CLIENT_CRT = certs_dir.joinpath("client.crt")
CLIENT_KEY = certs_dir.joinpath("client.key")
CRT_PATH = certs_dir.joinpath("ca.crt")

# config_path = Path(os.path.join("/etc", "iot-device-config", "mqtt_config.json"))
# with open(config_path, "r") as f:
#     mqtt_data = json.load(f)

# with open(os.path.join(os.getcwd(), "utils", "mqtt_commands.json"), "r") as f:
#     mqtt_commands = json.load(f)

# BROKER_URL = urlparse.urlparse(mqtt_data["brokerUrl"])

# USERNAME = mqtt_data["username"]
# PASSWORD = mqtt_data["password"]

# TOPIC_SUBSCRIBE = mqtt_data["topics"]["commands"]
# TOPIC_PUBLISH = mqtt_data["topics"]["status"]
# TOPIC_TELEMETRY = mqtt_data["topics"]["telemetry"]

def on_connect(client, userdata, flags, rc, properties=None):
    if rc == 0:
        print("Connected successfully to Mosquitto broker!")

        client.subscribe(TOPIC_SUBSCRIBE, qos=1)
        print(f"Subscribed to topic: {TOPIC_SUBSCRIBE}")
    else:
        print(f"Failed to connect, return code {rc}")

def on_message(client, userdata, msg):
    print(f"Received message on [{msg.topic}]: {msg.payload.decode()}")

    command = json.loads(msg.payload.decode())
    subprocess.run(mqtt_commands[command["command"]])

def on_disconnect(client, userdata, flags, reason_code, properties=None):
    if reason_code != 0:
        print(f"Unexpected disconnection. Disconnected with result code: {reason_code}")
    else:
        print("Disconnected successfully!")

response = requests.post(
    "https://192.168.1.158:8443/api/v1/devices/mqtt-request",
    cert=(CLIENT_CRT, CLIENT_KEY),
    verify=CRT_PATH,
    timeout=10
)

if response.status_code == 200:
    data = response.json()

TOPIC_SUBSCRIBE = data["mqtt"]["topics"]["commands"]
TOPIC_PUBLISH = data["mqtt"]["topics"]["status"]
TOPIC_TELEMETRY = data["mqtt"]["topics"]["telemetry"]
BROKER_URL = urlparse.urlparse(data["mqtt"]["brokerUrl"])

# Create MQTT client instance
client_id = f"edge_device_{uuid.uuid4().hex}"
client = mqtt.Client(
    client_id=client_id, 
    transport="tcp",
    protocol=mqtt.MQTTv5,
    callback_api_version=mqtt.CallbackAPIVersion.VERSION2
)

client.tls_set(
    ca_certs=certs_dir.joinpath("ca.crt"),
    certfile=certs_dir.joinpath("client.crt"),
    keyfile=certs_dir.joinpath("client.key")
)

client.tls_insecure_set(True)

# client.username_pw_set(USERNAME, PASSWORD)

client.on_connect = on_connect
client.on_message = on_message
client.on_disconnect = on_disconnect

# client.ws_set_options(path="/")

client.connect(BROKER_URL.hostname, BROKER_URL.port, keepalive=60)

print(f"Connecting to {BROKER_URL.geturl()}...")
client.loop_start()

try:
    counter = 0
    while True:

        payload = f'{{"status": "online"}}'
        result = client.publish(TOPIC_PUBLISH, payload, qos=1)

        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            print(f"Published to {TOPIC_PUBLISH}: {payload}")
        else:
            print("Failed to publish message")

        telemetry_payload = {}
        operating_temperature = subprocess.run(["cat", "/sys/class/thermal/thermal_zone0/temp"], capture_output=True, text=True)
        if operating_temperature.returncode == 0:
            telemetry_payload["Operating Temperature"] = operating_temperature.stdout.strip()

        result = client.publish(TOPIC_TELEMETRY, json.dumps(telemetry_payload), qos=0, retain=True)
        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            print(f"Published to {TOPIC_TELEMETRY}: {telemetry_payload}")
        else:
            print("Failed to publish message")

        counter += 1
        time.sleep(10)

except KeyboardInterrupt:
    print("Stopping script...")
    client.loop_stop()
    client.disconnect()
    print("Disconnected safely.")
