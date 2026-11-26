import os
import time
import json
import threading
import socket
from pathlib import Path
import mpv

# import pdb

class MPVService:

    def __init__(self):

        self._NODE_HOSTNAME = "nodejs"
        self._NODE_PORT = 3000

        # self._base_url = "https://192.168.1.158:8443/api/stream/playlist"
        self._base_url = f"http://{self._NODE_HOSTNAME}:{self._NODE_PORT}/iot/api/v1/stream/playlist"
        self._video_cache_dir = Path(os.environ["HOME"]).joinpath("video_cache")
        # self._certs_dir = Path("certs").resolve()
        os.makedirs(self._video_cache_dir, exist_ok=True)
        self._max_storage_bytes = 10 * 1024 ** 3

        self._socket_path = "/tmp/kronos_mpv.sock"
        self._streamswitch_socket_path = "/tmp/kronos_streamswitch.sock"

        connected_hdmi_outputs = self._get_connected_hdmi_outputs()
        self._player = self._initialize_mpv_player(connected_hdmi_outputs[0])

    def _send_track_update_via_socket(self, filename, path, status='playing'):

        "Sends current rack playback state to MQTTService via Unix Domain Socket"
        if not os.path.exists(self._socket_path):
            return
        
        try:
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.connect(self._socket_path)
            payload = json.dumps({
                "track": filename.split(".")[0],
                "path": path,
                "status": status,
                "timestamp": time.time()
            })
            client.sendall(payload.encode('utf-8'))
            client.close()
        except Exception as e:
            print(str(e))
            pass

    def _get_connected_hdmi_outputs(self):
        """
        Scans /sys/class/drm for connected HDMI ports.
        
        Returns:
            List of DRM connector names (e.g., ['HDMI-A-1', 'HDMI-A-2'])
            that have an active/connected display.
        """

        connected_hdmi_outputs = []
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
                    connected_hdmi_outputs.append(connector_name)
            except (PermissionError, OSError):
                continue

        if len(connected_hdmi_outputs) == 0:
            print("ERROR: No connected HDMI outputs found... exiting!")
            sys.exit(1)
        if len(connected_hdmi_outputs) > 1:
            print("WARNING: More than one HDMI output is active, choosing the first one in the list by default...")

        return connected_hdmi_outputs

    def _initialize_mpv_player(self, hdmi_output):
        
        mpv_opts = {
            "vo": "gpu",
            "drm_connector": hdmi_output,
            "hwdec": "v4l2m2m-copy",
            # "hwdec": "drm",
            "gpu_context": "drm",
            "gpu_api": "opengl",
            "opengl_es": "yes",

            # --- RAM Reduction Tweaks ---
            "opengl-pbo": "no",
            "scaler-resizes-only": "yes",
            "sws-scaler": "fast-bilinear",
            "hr-seek-framedrop": "yes",

            "ao": "alsa",
            "audio_device": "alsa/hdmi:CARD=vc4hdmi0,DEV=0",
            "audio_exclusive": "yes",
            "fullscreen": True,
            "osc": False,
            "osd_bar": False,
            "keep_open": True,
            "pause": True,
            "loop-playlist": "inf",
            "audio-delay": .25,

            "cache": "yes",
            "cache-secs": 10,
            "demuxer-max-bytes": "8MiB", # Limits total forward stream cache buffer
            "demuxer-max-back-bytes": "2MiB", # Restricts retained memory behind current playback position
            "stream-buffer-size": "32KiB", # Reduces I/O block buffer size for incoming HTTP chunks

            "input-ipc-server": self._streamswitch_socket_path
        }

        player = mpv.MPV(**mpv_opts)

        @player.property_observer('path')
        def track_playback(_name, value):
            if value:
                filename = os.path.basename(value)
                status = "paused" if player.core_idle else "playing"
                print(f"[Proof-of-Play] Track loaded ({status}) {filename}")
                self._send_track_update_via_socket(filename, value, status)

        @player.property_observer('core-idle')
        def track_core_idle(_name, is_idle):
            if is_idle is None:
                return
            current_path = player.path
            if not current_path:
                return
            
            filename = os.path.basename(current_path)
            if not is_idle:
                status = "playing"
            else:
                status = "paused" if player.pause else "buffering"

            print(f"[Proof-of-Play] Playback state: {status} ({filename})")
            self._send_track_update_via_socket(filename, current_path, status)

        return player

    def _get_hardware_id(self):
        try:
            with open('/sys/firmware/devicetree/base/serial-number', 'r') as f:
                return f.read().strip("\x00").strip()
        except Exception as e:
            print(f"Error reading hardware ID: {e}")
            return None

    def _fetch_playlist_from_cloud(self):

        import requests
        try:
            payload = {
                "hardware_id": self._get_hardware_id(),
            }
            response = requests.post(
                self._base_url,
                json=payload,
                timeout=10
                # cert=(
                #     self._certs_dir.joinpath("client.crt"), 
                #     self._certs_dir.joinpath("client.key")
                # ),
                # verify=self._certs_dir.joinpath("ca.crt"),
            )
            if response.status_code == 200:
                playlist_data = response.json()
                return playlist_data
            else:
                return None
        except requests.exceptions.ConnectionError as e:
            print(str(e))
            return None

    def _get_current_storage_usage(self):
        total = 0
        for item in self._video_cache_dir.iterdir():
            if item.is_file() and item.suffix != ".tmp":
                total += item.stat().st_size
        return total

    def _evict_oldest_asset(self, exclude_filepaths):
        
        files = []
        for item in self._video_cache_dir.iterdir():
            if item.suffix == ".tmp":
                continue
            if item not in exclude_filepaths:
                files.append((item.stat().st_mtime, item))

        if not files:
            return False
        
        files.sort(keys=lambda x: x[0]) # oldest first
        oldest_file = files[0][1]
        print(f"[Cache] Storage budget reached. Evicting old asset: {oldest_file.name}")

        if hasattr(self._player, 'playlist'):
            for idx, item in enumerate(self._player.playlist):
                if item.get('filename') == oldest_file:
                    if item.get('current') is True:
                        print(f"[Player] Skipping eviction/queue removal of currently active file.")
                        return False
                    
                    print(f"[Player] Removing evicted file from mpv queue at index {idx}")
                    self.player.playlist_remove(idx)
                    break

        try:
            oldest_file.unlink(missing_ok=True)
        except Exception as e:
            print(f"[Error] Failed to delete file from dist: {e}")
            return False
        return True

    def _update_player_playlist(self, local_files):
        
        if not local_files:
            return

        if not self._player.playlist:
            for i, filepath in enumerate(local_files):
                self._player.playlist_append(str(filepath))
            return
        
        # Check what's already in mpv's playlist and append newly downloaded files
        existing_paths = [item['filename'] for item in self._player.playlist]
        for filepath in local_files:
            if str(filepath) not in existing_paths:
                print(f"[Player] Dynamically appending new local file to active loop: {filepath.name}")
                # self._player.loadfile(filepath, 'append')
                self._player.playlist_append(str(filepath))

    @property
    def player(self):
        return self._player

    def sync_worker(self):

        local_cache = [x for x in self._video_cache_dir.rglob("*.mp4")]
        self._update_player_playlist(local_cache)

        interval = 10
        while True:
            print("[Sync Worker] Checking cloud for updates...")
            playlist = self._fetch_playlist_from_cloud()
            if playlist:
                interval = 14400
                active_files = []
                current_playing_path = self._player.path if hasattr(self._player, 'path') else None

                for item in playlist:
                    video_id = item["id"]
                    user_id, video_name = video_id.split("/")
                    filepath = self._video_cache_dir.joinpath(f'{video_name}.mp4')
                    temp_filepath = self._video_cache_dir.joinpath(f'{video_name}.tmp')
                    file_size_bytes = item['size_bytes']

                    # Already cached
                    if filepath.exists():
                        active_files.append(filepath)
                        continue

                    can_download = True
                    while (self._get_current_storage_usage() + file_size_bytes) > self._max_storage_bytes:
                        success = self._evict_oldest_asset(exclude_filepaths=
                            [Path(current_playing_path)] if current_playing_path else [])
                        if not success:
                            print(f'[Warning] Cannot fit {filepath.name}: 10GB limit hit and no files available to evict.')
                            can_download = False
                            break

                    if not can_download:
                        print(f"[Skip] Skipping download of {filepath.name} due to storage constraints")
                        continue

                    import requests
                    print(f"[Sync Worker] Downloading new asset: {filepath.name}")
                    try:
                        response = requests.get(item['url'], stream=True, timeout=30)
                        if response.status_code == 200:
                            with open(temp_filepath, 'wb') as f:
                                for chunk in response.iter_content(chunk_size=8192):
                                    if chunk:
                                        f.write(chunk)
                            os.rename(temp_filepath, filepath)
                            active_files.append(filepath)
                        else:
                            print(f"[Error] Failed to fetch {filepath.name}, status code: {response.status_code}")
                    except Exception as e:
                        print(f"[Error] Network exception during download: {e}")

                self._update_player_playlist(active_files)
            time.sleep(interval)

    def terminate_player(self):
        self._player.terminate()


if __name__ == "__main__":

    mpv_service = MPVService()
    # mpv_service.sync_worker()
    sync_thread = threading.Thread(target=mpv_service.sync_worker, daemon=True)
    sync_thread.start()

    print ("[Player] Waiting for initial files to sync and load...")
    while not mpv_service.player.playlist:
        time.sleep(0.5)

    print("[Player] Files loaded. Unpausing player to begin playback.")
    mpv_service.player.playlist_pos = 0
    mpv_service.player.pause = False

    try:
        while True:
            time.sleep(2)
    except KeyboardInterrupt:
        print("[Player] Shutting down...")
        mpv_service.terminate_player()
