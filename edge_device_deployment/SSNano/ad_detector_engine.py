import sys
import time
import glob
import tarfile
import tempfile
from pathlib import Path
import mpv
import numpy as np
import ai_edge_litert.interpreter as tflite

import pdb

sys.path.append(
    str(Path(__file__).parent.parent.parent)
)

from yamnet_official import pad_waveform, Params

class AcceleratedRealTimeAdDetectorEngine:

    def __init__(
        self,
        stage1_model_path,
        stage2_model_path,
        stage2b_model_path,
        stage3_model_path
    ):
        Params.tflite_compatible = True
        self.video_frame_shape=(224,224,3)
        self.seq_len = 10
        self.num_video_frames = 33
        self.feature_dim = 576      # MobileNetV3-Small feature dimension
        self.aggregated_dim = 1152  # Mean + Max pooled feature dimension
        self.audio_embed_dim = 1024 # YAMNet feature vector dimension
        self.tick_counter = 0

        connected_hdmi_outputs = self._get_connected_hdmi_connectors()
        if len(connected_hdmi_outputs) > 1:
            print("WARNING: More than one HDMI output is active, choosing the first one in the list by default...")
        self._initialize_mpv_player(
            hdmi_connector=connected_hdmi_outputs[0], 
            headless=False)
        pause_ad = True
        while True:
            if pause_ad:
                print("PAUSING")
                self.player.pause = True
                time.sleep(5)
            else:
                print("PLAYING")
                self.player.pause = False
                time.sleep(5)
            pause_ad ^= True

        # ---------------------------------------------------------------------
        # Initialize TFLite YAMNet Frontend
        # ---------------------------------------------------------------------
        self._initialize_yamnet_frontend()

        # ---------------------------------------------------------------------
        # Initialize Stage 1: MobileNet Single-Frame Feature Extractor
        # Input: (1, 224, 224, 3) -> Output: (1, 576)
        # ---------------------------------------------------------------------
        self._initialize_mobilenet_stage(stage1_model_path)

        # ---------------------------------------------------------------------
        # Initialize Stage 2a: Visual Feature Aggregator / Pooling
        # Input: (1, 33, 576) -> Output: (1, 10, 1152)
        # ---------------------------------------------------------------------
        self._initialize_visual_aggregator_stage(stage2_model_path)

        # ---------------------------------------------------------------------
        # Initialize Stage 2b: Single-Patch YAMNet Feature Extractor
        # Input: (1, 96, 64) -> Output: (1, 1024)
        # ---------------------------------------------------------------------
        self._initialize_yamnet_stage(stage2b_model_path)

        # ---------------------------------------------------------------------
        # Initialize Stage 3: Lightweight Fusion Transformer Classifier
        # Inputs: Audio Embeddings (1, 10, 1024) & Visual Context (1, 10, 1152)
        # ---------------------------------------------------------------------
        self._initialize_transformer_stage(stage3_model_path)

        # ---------------------------------------------------------------------
        # Ring Buffers & Pre-allocated TFLite Buffers
        # ---------------------------------------------------------------------
        # Visual raw feature ring buffer (33 frames x 576)
        self.video_feature_ring = np.zeros(
            (self.num_video_frames, self.feature_dim), dtype=np.float32)
        self.feature_ring_head = 0

        # Audio embedding sequence ring buffer (1, 10, 1024)
        self.audio_feature_ring = np.zeros(
            (1, self.seq_len, self.audio_embed_dim), dtype=np.float32)

        # Static TFLite input buffers
        self.stage1_input_buf = np.zeros((1, *self.video_frame_shape), dtype=np.float32)
        self.stage2_input_buf = np.zeros((1, self.num_video_frames, self.feature_dim), dtype=np.float32)  # (1, 33, 576)
        self.stage2b_input_buf = np.zeros((1, 96, 64), dtype=np.float32) # (1, 96, 64)

        # Helper offset arrays for fast continuous indexing
        self.vid_offsets = np.arange(-(self.num_video_frames - 1), 1)
        self.aud_offsets = np.arange(-(self.num_video_frames - 1), 1)

    def _initialize_yamnet_frontend(self):

        yamnet_tflite_location = Path(__file__).parent.parent.parent.joinpath(
            "local_weights", "yamnet_tflite", "yamnet_tflite.tar.gz")

        with tempfile.TemporaryDirectory() as yamnet_extract_dir:
            with tarfile.open(yamnet_tflite_location, "r:gz") as tar:
                tar.extractall(path=yamnet_extract_dir)

            self.yamnet_tflite_frontend = tflite.Interpreter(
                model_path=str(Path(yamnet_extract_dir).joinpath("1.tflite")),
                num_threads=4
            )

        self.waveform_input_idx = self.yamnet_tflite_frontend.get_input_details()[0]["index"]
        self.spectrogram_output_idx = self.yamnet_tflite_frontend.get_output_details()[2]["index"]

        self.yamnet_tflite_frontend.resize_tensor_input(self.waveform_input_idx, [15600], strict=True)
        self.yamnet_tflite_frontend.allocate_tensors()

    def _initialize_mobilenet_stage(self, stage1_model_path):

        self.stage1 = tflite.Interpreter(
            model_path=str(stage1_model_path), 
            num_threads=4
        )
        self.stage1.allocate_tensors()
        self.s1_in = self.stage1.get_input_details()[0]['index']
        self.s1_out = self.stage1.get_output_details()[0]['index']

    def _initialize_visual_aggregator_stage(self, stage2_model_path):

        self.stage2 = tflite.Interpreter(
            model_path=str(stage2_model_path),
            num_threads=4
        )
        self.stage2.allocate_tensors()
        self.s2_in = self.stage2.get_input_details()[0]['index']
        self.s2_out = self.stage2.get_output_details()[0]['index']

    def _initialize_yamnet_stage(self, stage2b_model_path):

        self.stage2b = tflite.Interpreter(
            model_path=str(stage2b_model_path),
            num_threads=4
        )
        self.stage2b.allocate_tensors()
        self.s2b_in = self.stage2b.get_input_details()[0]['index']
        self.s2b_out = self.stage2b.get_output_details()[0]['index']

    def _initialize_transformer_stage(self, stage3_model_path):

        self.stage3 = tflite.Interpreter(
            model_path=str(stage3_model_path), 
            num_threads=4
        )
        self.stage3.allocate_tensors()
        
        s3_inputs = self.stage3.get_input_details()
        for inp in s3_inputs:
            # Differentiate based on feature vector dimensions
            if inp['shape'][-1] == self.audio_embed_dim:    # (1, 10, 1024) -> Audio
                self.s3_audio_in = inp['index']
            elif inp['shape'][-1] == self.aggregated_dim:   # (1, 10, 1152) -> Visual
                self.s3_visual_in = inp['index']
                
        self.s3_out = self.stage3.get_output_details()[0]['index']

    def _initialize_mpv_player(
        self, 
        hdmi_connector: str, 
        headless: bool):
        
        mpv_opts = {
            "hwdec": "auto",
            "audio_device": "auto",
            "fullscreen": True,
            "keep_open": True,
            "pause": True
        }

        if headless:
            # DRM Direct rendering for Raspberry Pi OS Lite
            mpv_opts.update({
                "vo": "gpu",
                "gpu_context": "drm",
                "drm_connector": hdmi_connector
            })

        self.player = mpv.MPV(**mpv_opts)
        self.player['loop-playlist'] = 'inf'

        ad_files = sorted(glob.glob(str(Path(__file__).parent.joinpath("ad_folder", "*.mp4"))))
        if not ad_files:
            print(f"[MPV Warning] No MP4 files found in {ad_folder_path}")
        else:
            for ad_path in ad_files:
                self.player.playlist_append(ad_path)
            self.player.playlist_pos = 0
            print(f"[MPV Engine] Pre-loaded {len(ad_files)} ad videos on {hdmi_connector}.")

    def _get_connected_hdmi_connectors(self):
        """
        Scans /sys/class/drm for connected HDMI ports.
        
        Returns:
            List of DRM connector names (e.g., ['HDMI-A-1', 'HDMI-A-2'])
            that have an active/connected display.
        """
        drm_path = Path("/sys/class/drm")
        connected_connectors = []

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
                    connected_connectors.append(connector_name)
            except (PermissionError, OSError):
                continue

        return connected_connectors
        
    def predict(
        self, 
        shared_video_ring, 
        video_write_head, 
        shared_audio_ring, 
        audio_write_head
    ):
        """
        Executes 4-stage optimized inference:
        Stage 1:  (1, 224, 224, 3) -> (576,) single-frame visual feature
        Stage 2a: (1, 33, 576)     -> (1, 10, 1152) pooled visual sequence
        Stage 2b: (1, 96, 64)      -> (1, 1024) single-patch audio embedding
        Stage 3:  (1, 10, 1152) + (1, 10, 1024) -> (3,) class probabilities
        """
        self.tick_counter = (self.tick_counter + 1) % 3
        # =====================================================================
        # STAGE 1: Single Frame Visual Feature Extraction
        # =====================================================================
        latest_vid_idx = video_write_head.value
        latest_raw_frame = shared_video_ring[latest_vid_idx]
        self.stage1_input_buf[0] = latest_raw_frame[..., ::-1].astype(np.float32, copy=False)

        self.stage1.set_tensor(self.s1_in, self.stage1_input_buf)
        self.stage1.invoke()
        
        # Store (576,) feature vector in raw visual ring buffer
        latest_feature = self.stage1.get_tensor(self.s1_out)[0]
        self.video_feature_ring[self.feature_ring_head] = latest_feature
        
        current_feature_head = self.feature_ring_head
        self.feature_ring_head = (self.feature_ring_head + 1) % self.num_video_frames

        # =====================================================================
        # STAGE 2a: Visual Aggregator & Pooling
        # =====================================================================
        feat_indices = (current_feature_head + self.vid_offsets) % self.num_video_frames
        self.stage2_input_buf[0] = self.video_feature_ring[feat_indices]

        self.stage2.set_tensor(self.s2_in, self.stage2_input_buf)
        self.stage2.invoke()
        
        # Pooled output features: Shape (1, 10, 1152)
        pooled_visual_features = self.stage2.get_tensor(self.s2_out)
        
        # Only compute & shift YAMNet embedding every 3rd tick (every 480 ms / 7,680 samples)
        if self.tick_counter == 0:
            latest_aud_idx = audio_write_head.value
            
            # Grab last 6 audio frames (15,360 samples)
            aud_indices = (latest_aud_idx + self.aud_offsets[-6:]) % 33
            ordered_raw_audio = shared_audio_ring[aud_indices]
            
            mono_pcm = ordered_raw_audio.mean(axis=-1)\
                .reshape(-1)\
                .astype(np.float32) / 32768.0
            waveform_padded = pad_waveform(mono_pcm, Params)
            self.yamnet_tflite_frontend.set_tensor(
                self.waveform_input_idx, waveform_padded)
            self.yamnet_tflite_frontend.invoke()
            single_patch = self.yamnet_tflite_frontend.get_tensor(self.spectrogram_output_idx)

            self.stage2b_input_buf[0] = np.squeeze(single_patch, axis=0) if single_patch.ndim == 3 else single_patch
            self.stage2b.set_tensor(self.s2b_in, self.stage2b_input_buf)
            self.stage2b.invoke()
            
            latest_audio_embed = self.stage2b.get_tensor(self.s2b_out)  # (1, 1024)

            # Shift audio embedding ring buffer by 1 step
            self.audio_feature_ring[:, :-1, :] = self.audio_feature_ring[:, 1:, :]
            self.audio_feature_ring[:, -1, :] = latest_audio_embed

        # Stage 3 fusion runs EVERY tick (160 ms) using the current audio_feature_ring
        self.stage3.set_tensor(self.s3_audio_in, self.audio_feature_ring)
        self.stage3.set_tensor(self.s3_visual_in, pooled_visual_features)
        self.stage3.invoke()
        raw_probs = self.stage3.get_tensor(self.s3_out)[0]
        print(f"{raw_probs.round(3)}")


class FullRealTimeAdDetectorEngine:
    def __init__(
        self,
        model_path="ad_detector_fp16.tflite",
        sequence_length=10,
        video_frame_shape=(224, 224, 3),
        video_frames_per_audio=6,
    ):
        # 1. Initialize TFLite Interpreter
        self.interpreter = tflite.Interpreter(
            model_path=model_path, 
            num_threads=4,
        )
        self.interpreter.allocate_tensors()

        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()

        self.audio_idx = input_details[0]['index']
        self.video_idx = input_details[1]['index']
        self.output_idx = output_details[0]['index']

        # 2. Sequence Dimensions
        # 33 video frames and 10 audio chunks
        self.num_video_frames = (sequence_length - 1) * video_frames_per_audio // 2 + video_frames_per_audio
        self.video_frame_shape = video_frame_shape

        # Pre-allocate TFLite batch input buffers (1, 10, 96, 64) and (1, 33, 224, 224, 3)
        self.tflite_audio_input = np.zeros((1, sequence_length, 96, 64), dtype=np.float32)
        self.tflite_video_input = np.zeros((1, self.num_video_frames, *video_frame_shape), dtype=np.float32)

    def predict(
        self, 
        shared_video_ring, 
        video_write_head, 
        shared_audio_ring, 
        audio_write_head
    ):
        """
        Constructs zero-copy views, resizes video, computes audio features,
        and executes TFLite inference.
        """

        # 1. Fetch current index and build ordered 33-frame view
        # with video_write_head.get_lock():
        #     latest_vid_idx = video_write_head.value
        latest_vid_idx = video_write_head.value

        vid_indices = [
            (latest_vid_idx - (self.num_video_frames - 1) + i) % self.num_video_frames 
            for i in range(self.num_video_frames)
        ]

        # 2. Slice from shared memory buffer -> (33, 224, 224, 3) uint8 [BGR]
        raw_sequence = shared_video_ring[vid_indices]

        # 3. Vectorized BGR->RGB channel swap + float32 cast directly into TFLite input
        self.tflite_video_input[0][:] = raw_sequence[..., ::-1]

        # --- Reconstruct Temporally Ordered Audio View (84,480 PCM samples) ---
        # with audio_write_head.get_lock():
        #     latest_aud_idx = audio_write_head.value
        latest_aud_idx = audio_write_head.value

        # Pull all 33 ordered chunks
        aud_indices = [(latest_aud_idx - (33 - 1) + i) % 33 for i in range(33)]
        ordered_raw_audio = shared_audio_ring[aud_indices]  # Shape: (33, 2560, 2)

        # Flatten stereo to mono and normalize to [-1.0, 1.0] float32 -> (84480,)
        mono_pcm = ordered_raw_audio.mean(axis=-1).reshape(-1).astype(np.float32) / 32768.0

        waveform_padded = pad_waveform(mono_pcm, Params)
        # spectral_features = self.yamnet_frontend.get_log_mel_spectrogram(waveform_padded.numpy())
        _, spectral_features = waveform_to_log_mel_spectrogram_patches(
            waveform_padded, Params)
        self.tflite_audio_input[0] = spectral_features
        # self.tflite_audio_input = spectral_features

        # # --- C. Execute TFLite Forward Pass ---
        self.interpreter.set_tensor(self.audio_idx, self.tflite_audio_input)
        self.interpreter.set_tensor(self.video_idx, self.tflite_video_input)

        self.interpreter.invoke()

        # # Class index 1 = Commercial
        raw_probs = self.interpreter.get_tensor(self.output_idx)[0]
        ad_prob = float(raw_probs[1])
