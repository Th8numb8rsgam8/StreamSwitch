import time
import subprocess
import requests
from typing import List, Dict

import pdb

class Geolocation:

    NODE_HOSTNAME = "nodejs"
    NODE_PORT = 3000
    PATH = "/iot/api/v1/device/location"
    SERVICE_CONTROLLER = "/usr/local/bin/service-controller.sh"
    
    @classmethod
    def _get_hardware_id(cls):
        try:
            with open('/sys/firmware/devicetree/base/serial-number', 'r') as f:
                return f.read().strip("\x00").strip()
        except Exception as e:
            print(f"Error reading hardware ID: {e}")
            return None

    @classmethod
    def _is_valid_universally_administered_mac(cls, mac: str) -> bool:
        """Filters out broadcast, multicast, and locally administered (randomized) MACs."""
        mac_upper = mac.upper()
        if mac_upper == "FF:FF:FF:FF:FF:FF" or mac_upper.startswith("00:00:5E"):
            return False
        try:
            first_byte = int(mac_upper.split(":")[0], 16)
            if first_byte & 0b00000010:
                return False
        except (ValueError, IndexError):
            return False
        return True

    @classmethod
    def _scan_wifi_nmcli(cls, rescan: bool = True) -> List[Dict]:
        """
        Uses NetworkManager (`nmcli`) to scan BSSIDs, signal strength, and channels
        without monitor mode or root privileges.
        """
        
        # Trigger an explicit asynchronous hardware sweep across channels
        subprocess.run(
            ["sudo", cls.SERVICE_CONTROLLER, "wifi-rescan"],
            capture_output=True,
            text=True,
            check=False)
        
        time.sleep(5)

        # -t = terse (colon-separated), -e no = don't escape colons inside MAC addresses
        # Wait—escaping colons with `-e yes` makes splitting fields safe since MACs contain colons!
        cmd = [
            "nmcli", "-t", "-e", "yes",
            "-f", "BSSID,SIGNAL,CHAN",
            "device", "wifi", "list",
            "--rescan", "yes" if rescan else "no"
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=15)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"nmcli scan failed: {e.stderr.strip()}") from e
        
        aps = []
        for line in result.stdout.splitlines():
            if not line.strip():
                continue

            # Because `-e yes` escapes literal colons inside MACs as `\:`,
            # we temporarily replace `\:` before splitting on unescaped `:`
            parts = line.replace(r"\:", "|").split(":")
            if len(parts) < 3:
                continue

            mac = parts[0].replace("|", ":").lower()
            try:
                signal_pct = int(parts[1])
                channel = int(parts[2])
            except ValueError:
                continue

            if not cls._is_valid_universally_administered_mac(mac):
                continue

            # Convert NetworkManager's 0-100% quality scale back to approximate dBm
            rssi_dbm = round((signal_pct / 2) - 100)
            rssi_dbm = max(-100, min(-30, rssi_dbm))  # Clamp within valid Google API bounds

            aps.append({
                "macAddress": mac,
                "signalStrength": rssi_dbm,
                "channel": channel
            })

        # Deduplicate by BSSID (keeping strongest signal) and sort descending
        deduped = {}
        for ap in aps:
            mac = ap["macAddress"]
            if mac not in deduped or ap["signalStrength"] > deduped[mac]["signalStrength"]:
                deduped[mac] = ap
        
        return sorted(deduped.values(), key=lambda x: x["signalStrength"], reverse=True)

    @classmethod
    def get_device_location(
        cls, 
        force_rescan: bool = False, 
        allow_ip_fallback: bool = False) -> Dict:

        while True:
            wifi_aps = cls._scan_wifi_nmcli(rescan=force_rescan)
            if len(wifi_aps) >= 2: 
                break
            print(f"Insufficient valid APs ({len(wifi_aps)}) for trilateration.")
            time.sleep(10)

        payload = {
            "hardware_id": cls._get_hardware_id(),
            "considerIP": allow_ip_fallback,
            "wifiAccessPoints": wifi_aps
        }

        response = requests.post(
            f"http://{cls.NODE_HOSTNAME}:{cls.NODE_PORT}{cls.PATH}",
            json=payload,
            timeout=10
        )

        if response.status_code != 200:
            raise RuntimeError(f"Google API Error ({response.status_code}): {response.text}")

        return response.json()

if __name__ == "__main__":

    try:
        print("Scanning nearby Wi-Fi beacons via NetworkManager....")
        location_data = Geolocation.get_device_location(
            force_rescan=False, # Use cached NetworkManager list
            allow_ip_fallback=False # Strict trilateration mode requiring >=2 APs
        )

        lat = location_data["lat"]
        lon = location_data["lng"]
        accuracy = location_data["accuracy"]

        print("\n--- Geolocation Successful ---")
        print(f"Latitude {lat}")
        print(f"Longitude {lon}")
        print(f"Accuracy: \u00b1{accuracy} meters")

    except Exception as exc:
        print(f"\n[Error] Geolocation failed: {exc}")
        sys.exit(1)
