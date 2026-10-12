import os
import uuid
from pathlib import Path
import time
import json
import urllib.parse as urlparse
import paho.mqtt.client as mqtt

import pdb

config_path = Path(os.path.join("/etc", "iot-device-config", "mqtt_config.json"))
with open(config_path, "r") as f:
    mqtt_data = json.load(f)

BROKER_URL = urlparse.urlparse(mqtt_data["brokerUrl"])

USERNAME = mqtt_data["username"]
PASSWORD = mqtt_data["password"]

TOPIC_SUBSCRIBE = mqtt_data["topics"]["commands"]
TOPIC_PUBLISH = mqtt_data["topics"]["status"]

def on_connect(client, userdata, flags, rc, properties=None):
    if rc == 0:
        print("Connected successfully to Mosquitto broker!")

        client.subscribe(TOPIC_SUBSCRIBE, qos=1)
        print(f"Subscribed to topic: {TOPIC_SUBSCRIBE}")
    else:
        print(f"Failed to connect, return code {rc}")

def on_message(client, userdata, msg):
    print(f"Received message on [{msg.topic}]: {msg.payload.decode()}")

def on_disconnect(client, userdata, flags, reason_code, properties=None):
    if reason_code != 0:
        print(f"Unexpected disconnection. Disconnected with result code: {reason_code}")
    else:
        print("Disconnected successfully!")

# Create MQTT client instance
client_id = f"edge_device_{uuid.uuid4().hex}"
client = mqtt.Client(
    client_id=client_id, 
    transport="websockets",
    protocol=mqtt.MQTTv5,
    callback_api_version=mqtt.CallbackAPIVersion.VERSION2
)

client.username_pw_set(USERNAME, PASSWORD)

client.on_connect = on_connect
client.on_message = on_message
client.on_disconnect = on_disconnect

client.ws_set_options(path="/")

client.connect(BROKER_URL.hostname, BROKER_URL.port, keepalive=60)

print(f"Connecting to {BROKER_URL.geturl()}...")
client.loop_start()

try:
    counter = 0
    while True:

        payload = f'{{"device": "edge_pi", "counter": {counter}, "status": "active"}}'
        result = client.publish(TOPIC_PUBLISH, payload, qos=1)

        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            print(f"Published to {TOPIC_PUBLISH}: {payload}")
        else:
            print("Failed to publish message")

        counter += 1
        time.sleep(5)

except KeyboardInterrupt:
    print("Stopping script...")
    client.loop_stop()
    client.disconnect()
    print("Disconnected safely.")
