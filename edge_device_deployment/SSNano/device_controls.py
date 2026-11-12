import os
import sys
import re
import sys
import glob
import subprocess
from pathlib import Path


class DeviceController:

    def __init__(self):

        self.streaming_dev_addr = None
        self._phys_addr = None
        self._phys_addr_pattern = "(?:Physical Address\s*:\s*)(?P<physical_address>.*)"
        self._shell = os.environ["SHELL"]
        self._cec_cmd = "cec-ctl"
        self._cec_dev = "/dev/cec0"
        self._setup_cec_physical_addresses()

        self._connected_hdmi_outputs = []
        self._get_connected_hdmi_outputs()
        # self._initialize_mpv_player()

    def _setup_cec_physical_addresses(self):

        set_playback = subprocess.run(
            [
                self._shell, 
                "-c",
                self._cec_cmd,
                f"-d {self._cec_dev}",
                "--playback"
            ],
            capture_output=True,
            text=True
        )
        if set_playback.returncode == 0:
            phys_addr_check = re.search(self._phys_addr_pattern, set_playback.stdout)
            self._phys_addr = phys_addr_check.groupdict()["physical_address"]
            if self._phys_addr == "f.f.f.f":
                print("Physical address is not set, device HDMI output is not connected to TV... exiting.")
                sys.exit(1)
            print(f"{self._cec_dev} successffully set as playback device.")
        else:
            print(f"Failed to set {self._cec_dev} as playback device... exiting!.")
            sys.exit(1)

        self._streaming_dev_addr = "2.0.0.0" if self._phys_addr == "1.0.0.0" else "1.0.0.0"


    def run_cec_switch(self, current_stream):

        switch_to_dev = self._phys_addr if current_stream == "Ad" else self._streaming_dev_addr
        cec_switch_cmd = [
            self._cec_cmd,
            f"-d {self._cec_dev}",
            "--to 0",
            "--active-source",
            f"phys-addr={switch_to_dev}"
        ]

        switch_outputs = subprocess.run(
            " ".join(cec_switch_cmd),
            shell=True,
            capture_output=True,
            text=True
        )

    def _get_connected_hdmi_outputs(self):
        """
        Scans /sys/class/drm for connected HDMI ports.
        
        Returns:
            List of DRM connector names (e.g., ['HDMI-A-1', 'HDMI-A-2'])
            that have an active/connected display.
        """
        drm_path = Path("/sys/class/drm")

        if not drm_path.exists():
            return connected_connectors

        # Iterate over all cardX-HDMI-* directories in sysfs
        for status_file in drm_path.glob("card*-HDMI-*/status"):
            try:
                status = status_file.read_text().strip()
                if status == "connected":

                    # Extract connector name (e.g., 'card0-HDMI-A-1' -> 'HDMI-A-2')
                    folder_name = status_file.parent.name
                    connector_name = folder_name.split("-", 1)[1]
                    self._connected_hdmi_outputs.append(connector_name)
            except (PermissionError, OSError):
                continue

        if len(self._connected_hdmi_outputs) == 0:
            print("ERROR: No connected HDMI outputs found... exiting!")
            sys.exit(1)
        if len(self._connected_hdmi_outputs) > 1:
            print("WARNING: More than one HDMI output is active, choosing the first one in the list by default...")

if __name__ == "__main__":
    device_controller = DeviceControler()
