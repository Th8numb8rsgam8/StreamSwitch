import tempfile
import subprocess


class NetworkManager:

    SERVICE_CONTROLLER = "/usr/local/bin/service-controller.sh"

    @classmethod
    def _get_saved_profiles(cls):
    
        try:
    
            result = subprocess.run(
                ["nmcli", "-t", "-f", "NAME", "connection", "show"],
                capture_output=True,
                text=True,
                check=True
            )
    
            return {line.strip() for line in result.stdout.strip().split("\n") if line.strip()}
        except subprocess.CalledProcessError:
            return set()
    
    @classmethod
    def _get_visible_ssids(cls):
    
        try:
            result = subprocess.run(
                ["nmcli", "-t", "-f", "SSID", "dev", "wifi", "list"],
                capture_output=True,
                text=True,
                check=True
            )
    
            ssids = set()
            for line in result.stdout.strip().split("\n"):
                ssid = line.strip()
                if ssid and ssid != "--":
                    ssids.add(ssid)
            return ssids
        except subprocess.CalledProcessError:
            return set()
    
    @classmethod
    def get_connectable_profiles(cls):
    
        saved = cls._get_saved_profiles()
        visible = cls._get_visible_ssids()
        connectable = saved.intersection(visible)

        return list(connectable)
    
    @classmethod
    def check_online_status(cls, host="1.1.1.1", timeout=3):
        try:
            subprocess.run(
                ["ping", "-c", "1", "-W", str(timeout), host],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True
            )
            return True
        except subprocess.CalledProcessError:
            return False
    
    @classmethod
    def get_current_wifi_ssid(cls):
    
        try:
            result = subprocess.run(
                [
                    "nmcli",
                    "-t",
                    "-f",
                    "active,ssid",
                    "dev",
                    "wifi"
                ],
                capture_output=True,
                text=True,
                check=True
            )
            for line in result.stdout.strip().split("\n"):
                if line.startswith("yes:"):
                    return line.split(":", 1)[1]
    
        except Exception:
            pass
        return None
    
    @classmethod
    def _delete_stale_profile(cls, profile_name):
    
        try:
            result = subprocess.run(
                ["nmcli", "-g", "NAME", "connection", "show"],
                capture_output=True,
                text=True,
                check=True
            )
    
            saved_profiles = [line.strip() for  line in result.stdout.splitlines()]
    
            if profile_name in saved_profiles:
                print(f"Stale profile found for '{profile_name}'. Deleting...")
                # subprocess.run(
                #     ["sudo", "nmcli", "connection", "delete", "id", profile_name],
                #     capture_output=True,
                #     check=True
                # )
                subprocess.run(
                    ["sudo", cls.SERVICE_CONTROLLER, "connection-delete", profile_name],
                    check=True
                )
                print(f"Successfully removed stale profile '{profile_name}'.")
                return True
        except subprocess.CalledProcessError as e:
            print(f"Warning while managing profiles: {e.stderr.strip() if e.stderr else ''}")
        return False

    @classmethod
    def delete_connection(cls, profile_name):
    
        try:
            # result = subprocess.run(
            #     ["sudo", "nmcli", "connection", "delete", "id", profile_name],
            #     capture_output=True,
            #     check=True
            # )
            result = subprocess.run(
                ["sudo", cls.SERVICE_CONTROLLER, "connection-delete", profile_name],
                capture_output=True,
                check=True
            )
            if result.returncode == 0:
                print(f"Disconnected from '{profile_name}'.")
                return True
        except subprocess.CalledProcessError as e:
            print(f"Warning while managing profiles: {e.stderr.strip() if e.stderr else ''}")
        return False
    
    @classmethod
    def connect_new_wifi_securely(cls, ssid, password):
    
        cls._delete_stale_profile(ssid)
    
        print(f"Scanning and connecting directly to '{ssid}'...")
    
        # cmd = ["sudo", "nmcli", "--ask", "dev", "wifi", "connect", ssid]
        cmd = ["sudo", cls.SERVICE_CONTROLLER, "wifi-connect", ssid]
    
        try:
            result = subprocess.run(
                cmd,
                input=f"{password}\n",
                capture_output=True,
                text=True,
                check=True
            )
            print(f"Successfully connected to '{ssid}'!")
            return True
    
        except subprocess.CalledProcessError as e:
            print(f"Connection failed: {e.stderr.strip() if e.stderr else e.stdout.strip()}")
            return False
    
    @classmethod 
    def connect_existing_profile(cls, profile_name):
    
        try:
            print(f"Attempting to bring up existing profile: {profile_name}...")
            # cmd = ["sudo", "nmcli", "connection", "up", "id", profile_name]
            cmd = ["sudo", cls.SERVICE_CONTROLLER, "connection-up", profile_name]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return True
        except subprocess.CalledProcessError:
            return False
