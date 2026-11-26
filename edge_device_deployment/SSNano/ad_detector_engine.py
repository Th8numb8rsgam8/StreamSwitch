import sys
import math
import json
import socket
import tarfile
import tempfile
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import ai_edge_litert.interpreter as tflite
from .real_time_state_machine import SSNanoStateMachine
from .device_controls import DeviceController

import pdb

class AcceleratedRealTimeAdDetectorEngine:

    def __init__(
        self,
        stage1_model_path,
        stage2_model_path,
        stage2b_model_path,
        stage3_model_path,
    ):
        self.dev_controller = DeviceController()
        self.state_machine = SSNanoStateMachine(
            low_threshold=0.250,
            high_threshold=0.750,
            window_size=12)
        self.current_state = "CONTENT"

        Params.tflite_compatible = True
        self.video_frame_shape=(224,224,3)
        self.seq_len = 10
        self.num_video_frames = 33
        self.feature_dim = 576      # MobileNetV3-Small feature dimension
        self.aggregated_dim = 1152  # Mean + Max pooled feature dimension
        self.audio_embed_dim = 1024 # YAMNet feature vector dimension
        self.tick_counter = 0
        self.streamswitch_socket_path = "/tmp/kronos_streamswitch.sock"
        self.pause_mpv_playlist(True)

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

    def pause_mpv_playlist(self, pause):

        payload = {"command": ["set_property", "pause", pause]}
        message = json.dumps(payload) + "\n"

        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.connect(self.streamswitch_socket_path)
                sock.sendall(message.encode('utf-8'))
        except Exception as e:
            print(f"[Error] Failed to send pause command to MPV: {e}")

    def _pad_waveform(self, waveform: np.ndarray, params) -> np.ndarray:
        """Pads waveform with silence if needed to get an integral number of patches."""
        # Convert input to a 1D float32 NumPy array if it isn't one already
        waveform = np.asarray(waveform, dtype=np.float32)

        # Calculate minimum required waveform length
        min_waveform_seconds = (
            params.patch_window_seconds
            + params.stft_window_seconds
            - params.stft_hop_seconds
        )
        min_num_samples = int(min_waveform_seconds * params.sample_rate)
        num_samples = waveform.shape[0]

        num_padding_samples = max(0, min_num_samples - num_samples)

        # Round up to an integral number of patch hops
        num_samples = max(num_samples, min_num_samples)
        num_samples_after_first_patch = num_samples - min_num_samples
        hop_samples = int(params.patch_hop_seconds * params.sample_rate)

        num_hops_after_first_patch = math.ceil(
            num_samples_after_first_patch / hop_samples
        )
        num_padding_samples += (
            hop_samples * num_hops_after_first_patch - num_samples_after_first_patch
        )

        # Pad with zeros using NumPy
        padded_waveform = np.pad(
            waveform, (0, num_padding_samples), mode='constant', constant_values=0.0
        )

        return padded_waveform

    def _initialize_yamnet_frontend(self):

        if "__compiled__" in globals():
            yamnet_tflite_location = Path(sys.argv[0]).parent.parent.joinpath("yamnet_tflite.tar.gz")
        else:
            yamnet_tflite_location = Path(__file__).parent.parent.parent.joinpath(
                "local_weights", "yamnet_tflite", "yamnet_tflite.tar.gz")

        with tempfile.TemporaryDirectory() as yamnet_extract_dir:
            with tarfile.open(yamnet_tflite_location, "r:gz") as tar:
                tar.extractall(path=yamnet_extract_dir)

            self.yamnet_tflite_frontend = tflite.Interpreter(
                model_path=str(Path(yamnet_extract_dir).joinpath("1.tflite")),
                num_threads=1
            )

        self.waveform_input_idx = self.yamnet_tflite_frontend.get_input_details()[0]["index"]
        self.spectrogram_output_idx = self.yamnet_tflite_frontend.get_output_details()[2]["index"]

        self.yamnet_tflite_frontend.resize_tensor_input(self.waveform_input_idx, [15600], strict=True)
        self.yamnet_tflite_frontend.allocate_tensors()

    def _initialize_mobilenet_stage(self, stage1_model_path):

        self.stage1 = tflite.Interpreter(
            model_path=str(stage1_model_path), 
            num_threads=1
        )
        self.stage1.allocate_tensors()
        self.s1_in = self.stage1.get_input_details()[0]['index']
        self.s1_out = self.stage1.get_output_details()[0]['index']

    def _initialize_visual_aggregator_stage(self, stage2_model_path):

        self.stage2 = tflite.Interpreter(
            model_path=str(stage2_model_path),
            num_threads=1
        )
        self.stage2.allocate_tensors()
        self.s2_in = self.stage2.get_input_details()[0]['index']
        self.s2_out = self.stage2.get_output_details()[0]['index']

    def _initialize_yamnet_stage(self, stage2b_model_path):

        self.stage2b = tflite.Interpreter(
            model_path=str(stage2b_model_path),
            num_threads=1
        )
        self.stage2b.allocate_tensors()
        self.s2b_in = self.stage2b.get_input_details()[0]['index']
        self.s2b_out = self.stage2b.get_output_details()[0]['index']

    def _initialize_transformer_stage(self, stage3_model_path):

        self.stage3 = tflite.Interpreter(
            model_path=str(stage3_model_path), 
            num_threads=2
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
        
        start_idx = (current_feature_head + 1) % self.num_video_frames
        if start_idx == 0:
            np.copyto(self.stage2_input_buf[0], self.video_feature_ring)
        else:
            np.copyto(self.stage2_input_buf[0, :-start_idx], self.video_feature_ring[start_idx:])
            np.copyto(self.stage2_input_buf[0, -start_idx:], self.video_feature_ring[:start_idx])

        # feat_indices = (current_feature_head + self.vid_offsets) % self.num_video_frames
        # self.stage2_input_buf[0] = self.video_feature_ring[feat_indices]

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
            waveform_padded = self._pad_waveform(mono_pcm, Params)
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
        self.state_machine.process_stride(raw_probs.round(3))

        if self.state_machine.current_state != self.current_state:
            self.current_state = self.state_machine.current_state
            self.dev_controller.run_cec_switch(self.current_state)
            if self.current_state == "CONTENT":
                self.pause_mpv_playlist(True)
            elif self.current_state == "AD":
                self.pause_mpv_playlist(False)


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

        waveform_padded = self._pad_waveform(mono_pcm, Params)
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


"""Hyperparameters for YAMNet."""
# The following hyperparameters (except patch_hop_seconds) were used to train YAMNet,
# so expect some variability in performance if you change these. The patch hop can
# be changed arbitrarily: a smaller hop should give you more patches from the same
# clip and possibly better performance at a larger computational cost.
@dataclass(frozen=True)  # Instances of this class are immutable.
class Params:
  sample_rate: float = 16000.0
  stft_window_seconds: float = 0.025
  stft_hop_seconds: float = 0.010
  mel_bands: int = 64
  mel_min_hz: float = 125.0
  mel_max_hz: float = 7500.0
  log_offset: float = 0.001
  patch_window_seconds: float = 0.96
  patch_hop_seconds: float = 0.48

  @property
  def patch_frames(self):
    return int(round(self.patch_window_seconds / self.stft_hop_seconds))

  @property
  def patch_bands(self):
    return self.mel_bands

  num_classes: int = 521
  conv_padding: str = 'same'
  batchnorm_center: bool = True
  batchnorm_scale: bool = False
  batchnorm_epsilon: float = 1e-4
  classifier_activation: str = 'sigmoid'

  tflite_compatible: bool = False
