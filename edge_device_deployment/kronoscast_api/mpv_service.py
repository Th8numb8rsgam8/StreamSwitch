import os
import time
import requests
import threading
from pathlib import Path
import mpv

import pdb

class MPVService:

    def __init__(self):

        self._base_url = "https://192.168.1.158:8443/api/stream/playlist"
        self._video_cache_dir = Path(os.environ["HOME"]).joinpath("video_cache")
        self._certs_dir = Path("certs").resolve()
        os.makedirs(self._video_cache_dir, exist_ok=True)
        self._max_storage_bytes = 10 * 1024 ** 3

        connected_hdmi_outputs = self._get_connected_hdmi_outputs()
        self._player = self._initialize_mpv_player(connected_hdmi_outputs[1])
        pdb.set_trace()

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
            "ao": "alsa",
            "audio_device": "alsa/hdmi:CARD=vc4hdmi1,DEV=0",
            "audio_exclusive": "yes",
            "fullscreen": True,
            "osc": False,
            "osd_bar": False,
            "keep_open": True,
            "pause": True,
            "loop_playlist": "inf",

            "cache": "yes",
            "demuxer-max-bytes": "24MiB", # Limits total forward stream cache buffer
            "demuxer-max-back-bytes": "4MiB", # Restricts retained memory behind current playback position
            "stream-buffer-size": "64KiB" # Reduces I/O block buffer size for incoming HTTP chunks
        }

        player = mpv.MPV(**mpv_opts)
        # player['loop-playlist'] = 'inf'

        # player.play(playlist_data[0]["url"])
        # for item in playlist_data:
            # player.command('loadfile', item["url"], 'append')

        # player["audio-delay"] = .25
        # player.playlist_pos = 1
        # print("Playlist successfully initialized and running on DRM overlay")

        @player.property_observer('path')
        def track_playback(_name, value):
            if value:
                print(f"[Proof-of-Play] Rendering: {os.path.basename(value)}")

        return player

    def _fetch_playlist_from_cloud(self):

        response = requests.get(
            self._base_url,
            cert=(
                self._certs_dir.joinpath("client.crt"), 
                self._certs_dir.joinpath("client.key")
            ),
            verify=self._certs_dir.joinpath("ca.crt"),
        )
        pdb.set_trace()
        if response.status_code == 200:
            playlist_data = response.json()
            return playlist_data
        else:
            return None

    def _get_current_storage_usage(self):
        total = 0
        for item in self._video_cache_dir.iterdir():
            if item.is_file() and item.suffix != ".tmp":
                total += item.stat().st_size
        return total

    def _evict_oldest_asset(self, exlude_filepaths):
        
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
                self._player.playlist_append(filepath)
            return
        
        # Check what's already in mpv's playlist and append newly downloaded files
        existing_paths = [item['filename'] for item in self._player.playlist]
        for filepath in local_files:
            if filepath not in existing_paths:
                print(f"[Player] Dynamically appending new local file to active loop: {filepath.name}")
                # self._player.loadfile(filepath, 'append')
                self._player.playlist_append(filepath)

    def sync_worker(self):

        while True:
            print("[Sync Worker] Checking cloud for updates...")
            playlist = self._fetch_playlist_from_cloud()
            if playlist:

                active_files = []
                current_playing_path = self_player.path if hasattr(self._player, 'path') else None

                for item in playlist:
                    filepath = self._video_cache_dir.joinpath(f'{item["id"]}.mp4')
                    temp_filepath = self._video_cache_dir.joinpath(f'{item["id"]}.tmp')
                    file_size_bytes = item['size'] * 1024 * 1024

                    # Already cached
                    if filepath.exists():
                        active_files.append(filepath)
                        continue

                    can_download = True
                    while (self._get_current_storage_usage() + file_size_bytes) > self._max_storage_bytes:
                        success = self._evict_oldest_asset(exclude_filepaths=
                            [current_playing_path] if current_playing_path else [])
                        if not success:
                            print(f'[Warning] Cannot fit {filepath.name}: 10GB limit hit and no files available to evict.')
                            can_download = False
                            break

                    if not can_download:
                        print(f"[Skip] Skipjping download of {filepath.name} due to storage constraints")
                        continue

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
            time.sleep(14400)

    def terminate_player(self):
        self._player.terminate()


if __name__ == "__main__":

    mpv_service = MPVService()
    mpv_service.sync_worker()
    # sync_thread = threading.Thread(target=MPVService.sync_worker, daemon=True)
    # sync_thread.start()

    try:
        while True:
            time.sleep(2)
    except KeyboardInterrupt:
        print("[Player] Shutting down...")
        mpv_service.terminate_player()

