import sys
import time
from datetime import datetime
import multiprocessing as mp
from multiprocessing import shared_memory
import numpy as np
import cv2
import pyaudio
import librosa
import tflite_runtime.interpreter as tflite

import pdb


class RealTimeAdDetectorEngine:
    def __init__(
        self,
        model_path="ad_detector_fp16.tflite",
        sequence_length=10,
        video_frame_shape=(224, 224, 3),
        video_frames_per_audio=6,
        trigger_threshold=0.610,
        release_threshold=0.290,
        history_window=6
    ):
        # 1. Initialize TFLite Interpreter
        self.interpreter = tflite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()

        self.audio_idx = input_details[0]['index']
        self.video_idx = input_details[1]['index']
        self.output_idx = output_details[0]['index']

        # 2. Sequence Dimensions
        # 33 video frames and 10 audio chunks
        self.num_video_frames = (sequence_length - 1) * video_frames_per_audio // 2 + video_frames_per_audio
        self.num_audio_chunks = sequence_length
        self.video_frame_shape = video_frame_shape

        # Pre-allocate TFLite batch input buffers (1, 10, 96, 64) and (1, 33, 224, 224, 3)
        self.tflite_audio_input = np.zeros((1, sequence_length, 96, 64), dtype=np.float32)
        self.tflite_video_input = np.zeros((1, self.num_video_frames, *video_frame_shape), dtype=np.float32)

        # 3. State Machine & Hysteresis
        self.trigger_threshold = trigger_threshold
        self.release_threshold = release_threshold
        self.history_window = history_window
        self.prob_history = []
        self.is_ad_active = False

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
        with self.video_write_head.get_lock():
            latest_vid_idx = self.video_write_head.value

        vid_indices = [
            (latest_vid_idx - (self.num_video_frames - 1) + i) % self.num_video_frames 
            for i in range(self.num_video_frames)
        ]

        # 2. Slice from shared memory buffer -> (33, 224, 224, 3) uint8 [BGR]
        raw_sequence = self.shared_video_ring[vid_indices]

        # 3. Vectorized BGR->RGB channel swap + float32 cast directly into TFLite input
        self.tflite_video_input[0][:] = raw_sequence[..., ::-1]

        # --- Reconstruct Temporally Ordered Audio View (84,480 PCM samples) ---
        with audio_write_head.get_lock():
            latest_aud_idx = audio_write_head.value

        # Pull all 33 ordered chunks
        aud_indices = [(latest_aud_idx - (33 - 1) + i) % 33 for i in range(33)]
        ordered_raw_audio = shared_audio_ring[aud_indices]  # Shape: (33, 2560, 2)

        # Flatten stereo to mono and normalize to [-1.0, 1.0] float32 -> (84480,)
        mono_pcm = ordered_raw_audio.mean(axis=-1).reshape(-1).astype(np.float32) / 32768.0

        # Extract Mel-Spectrogram across the full 84,480 PCM array
        # Window length: 25ms (400 samples), Hop length: 10ms (160 samples), 64 mel bins
        stft_spec = librosa.feature.melspectrogram(
            y=mono_pcm,
            sr=16000,
            n_fft=512,
            win_length=400,
            hop_length=160,
            n_mels=64,
            fmin=125,
            fmax=7500
        )

        # Convert to log-mel scale -> Shape roughly (528, 64)
        log_mel_spec = librosa.power_to_db(stft_spec, ref=np.max).T

        # Slice or reshape into 10 patches of (96, 64) with 0.48s hop (48 STFT frames)
        # 96 STFT frames = 0.96s per patch
        audio_patches = np.zeros((10, 96, 64), dtype=np.float32)
        for i in range(10):
            start_frame = i * 48  # 0.48s hop = 48 frames
            end_frame = start_frame + 96
            if end_frame <= log_mel_spec.shape[0]:
                audio_patches[i] = log_mel_spec[start_frame:end_frame, :]

        self.tflite_audio_input[0] = audio_patches

        # --- C. Execute TFLite Forward Pass ---
        self.interpreter.set_tensor(self.audio_idx, self.tflite_audio_input)
        self.interpreter.set_tensor(self.video_idx, self.tflite_video_input)
        self.interpreter.invoke()

        # Class index 1 = Commercial
        raw_probs = self.interpreter.get_tensor(self.output_idx)[0]
        ad_prob = float(raw_probs[1])

        # --- D. Hysteresis State Machine Evaluation ---
        self.prob_history.append(ad_prob)
        if len(self.prob_history) > self.history_window:
            self.prob_history.pop(0)

        smoothed_prob = sum(self.prob_history) / len(self.prob_history)

        if not self.is_ad_active and smoothed_prob >= self.trigger_threshold:
            self.is_ad_active = True
            print(f"\n[STATE CHANGE] COMMERCIAL TRIGGERED | Prob: {smoothed_prob:.3f} >= {self.trigger_threshold}")
        elif self.is_ad_active and smoothed_prob <= self.release_threshold:
            self.is_ad_active = False
            print(f"\n[STATE CHANGE] PROGRAM RETURNED | Prob: {smoothed_prob:.3f} <= {self.release_threshold}")

        return smoothed_prob, self.is_ad_active


class VideoCaptureProcessZeroCopy(mp.Process):
    def __init__(
        self,
        write_head,
        deposit_name,
        video_device_index=0,
        frame_shape=(224, 224, 3),
        num_frames=33,
        target_interval_sec=0.160,  # Exact 160ms = 6.25 FPS
        synchronizer=None,
        buffer_ready_event=None,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.write_head = write_head
        self.deposit_name = deposit_name
        self.target_shape = frame_shape
        self.num_frames = num_frames
        self.video_device_index = video_device_index
        self.target_interval_sec = target_interval_sec
        self.synchronizer = synchronizer
        self.buffer_ready_event = buffer_ready_event

    def run(self):
        # 1. Attach to shared memory ring buffer
        shm = shared_memory.SharedMemory(name=self.deposit_name)
        ring_buffer = np.ndarray(
            (self.num_frames, *self.target_shape), 
            dtype=np.uint8, 
            buffer=shm.buf
        )

        # 2. Open hardware camera device
        cap = cv2.VideoCapture(self.video_device_index)
        if not cap.isOpened():
            print(f"[VideoProcess] Error: Unable to open capture index {self.video_device_index}")
            sys.exit(1)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        # Temporary buffer for full-res capture to avoid dynamic memory allocation
        raw_frame = np.empty((480, 640, 3), dtype=np.uint8)

        # Warm-up camera sensor
        for _ in range(5):
            cap.grab()

        if self.synchronizer:
            self.synchronizer.wait()

        current_idx = 0
        # Schedule the next frame tick relative to high-precision timer
        next_sample_time = time.perf_counter()
        
        while True:
            now = time.perf_counter()

            if now >= next_sample_time:
                # Advance deadline by exact 160ms increment to prevent cumulative drift
                next_sample_time += self.target_interval_sec

                # 1. Retrieve full 640x480 frame from hardware queue
                ret = cap.retrieve(raw_frame) if cap.grab() else cap.read(raw_frame)[0]

                if ret:
                    # 2. Resize into shared memory slot (224, 224, 3) in background thread
                    cv2.resize(
                        raw_frame, 
                        (self.target_shape[1], self.target_shape[0]), 
                        dst=ring_buffer[current_idx], 
                        interpolation=cv2.INTER_LINEAR
                    )

                    with self.write_head.get_lock():
                        self.write_head.value = current_idx
                    current_idx = (current_idx + 1) % self.num_frames

                    if not self.buffer_ready_event.is_set():
                        if current_idx == (self.num_frames - 1):
                            self.buffer_ready_event.set()
            else:
                # Flush OS/V4L2 hardware driver buffer so we never decode stale cached frames
                cap.grab()
                time.sleep(0.002)

class AudioCaptureProcessZeroCopy(mp.Process):
    def __init__(
        self,
        write_head,
        deposit_name,
        audio_device_index=1,
        target_chunk=2560,       # Downsampled output samples at 16kHz
        channels=2,
        num_chunks=33,
        synchronizer=None,
        buffer_ready_event=None,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.write_head = write_head
        self.deposit_name = deposit_name
        self.target_chunk = target_chunk  # 2560 samples @ 16kHz = 160ms
        self.channels = channels
        self.num_chunks = num_chunks
        self.audio_device_index = audio_device_index
        self.synchronizer = synchronizer
        self.buffer_ready_event = buffer_ready_event

    def run(self):
        shm = shared_memory.SharedMemory(name=self.deposit_name)
        ring_buffer = np.ndarray(
            (self.num_chunks, self.target_chunk, self.channels),
            dtype=np.int16,
            buffer=shm.buf
        )

        p = pyaudio.PyAudio()
        native_rate = 16000
        read_frames = self.target_chunk

        # Try native 16kHz first; fallback to 48kHz hardware capture
        try:
            stream = p.open(
                format=pyaudio.paInt16,
                channels=self.channels,
                rate=16000,
                input=True,
                input_device_index=self.audio_device_index,
                frames_per_buffer=self.target_chunk
            )
        except OSError:
            native_rate = 48000
            read_frames = self.target_chunk * 3  # Read 7680 samples @ 48kHz
            stream = p.open(
                format=pyaudio.paInt16,
                channels=self.channels,
                rate=48000,
                input=True,
                input_device_index=self.audio_device_index,
                frames_per_buffer=read_frames
            )

        if self.synchronizer:
            self.synchronizer.wait()

        current_idx = 0

        while True:
            # Block until 160ms of audio arrives from hardware ALSA driver
            data = stream.read(read_frames, exception_on_overflow=False)
            print(f"\033[31m {datetime.now()} \033[0m")
            numpy_data = np.frombuffer(data, dtype=np.int16).reshape(read_frames, self.channels)

            if native_rate == 48000:
                # 3:1 Downsample: Pick every 3rd sample -> (2560, channels)
                ring_buffer[current_idx] = numpy_data[::3]
            else:
                ring_buffer[current_idx] = numpy_data

            # Update write head atomically
            with self.write_head.get_lock():
                self.write_head.value = current_idx

            current_idx = (current_idx + 1) % self.num_chunks
            if not self.buffer_ready_event.is_set():
                if current_idx == (self.num_chunks - 1):
                    self.buffer_ready_event.set()

def main():
    VIDEO_DEVICE_INDEX = 0
    AUDIO_DEVICE_INDEX = 1

    VIDEO_FRAME_SHAPE = (224, 224, 3)
    NUM_VIDEO_FRAMES = 33

   # Constants
    AUDIO_CHUNK_SIZE = 2560   # 160ms chunk at 16kHz
    NUM_AUDIO_CHUNKS = 33     # 33 chunks * 2560 = 84,480 samples (~5.28s context window)
    NUM_AUDIO_CHANNELS = 2

    # 1. Allocate Shared Memory Buffers
    video_buf_shape = (NUM_VIDEO_FRAMES, *VIDEO_FRAME_SHAPE)
    audio_buf_shape = (NUM_AUDIO_CHUNKS, AUDIO_CHUNK_SIZE, NUM_AUDIO_CHANNELS)

    video_shm = shared_memory.SharedMemory(
            create=True, 
            size=int(np.prod(video_buf_shape) * np.uint8().itemsize))

    audio_shm = shared_memory.SharedMemory(
            create=True, 
            size=int(np.prod(audio_buf_shape) * np.int16().itemsize))

    # Shared views in the main process
    shared_video_ring = np.ndarray(
            video_buf_shape, 
            dtype=np.uint8, 
            buffer=video_shm.buf)

    shared_audio_ring = np.ndarray(
            audio_buf_shape, 
            dtype=np.int16, 
            buffer=audio_shm.buf)

    # Atomic write head counters
    video_write_head = mp.Value('i', 0)
    audio_write_head = mp.Value('i', 0)

    video_ready_evt = mp.Event()
    audio_ready_evt = mp.Event()
    stream_synchronizer = mp.Event()

    # 2. Launch Subprocesses
    video_process = VideoCaptureProcessZeroCopy(
        write_head=video_write_head,
        deposit_name=video_shm.name,
        video_device_index=VIDEO_DEVICE_INDEX,
        frame_shape=VIDEO_FRAME_SHAPE,
        num_frames=NUM_VIDEO_FRAMES,
        synchronizer=stream_synchronizer,
        buffer_ready_event=video_ready_evt,
        name="Video_Capture_Process"
    )

    audio_process = AudioCaptureProcessZeroCopy(
        write_head=audio_write_head,
        deposit_name=audio_shm.name,
        audio_device_index=AUDIO_DEVICE_INDEX,
        target_chunk=AUDIO_CHUNK_SIZE,
        channels=NUM_AUDIO_CHANNELS,
        num_chunks=NUM_AUDIO_CHUNKS,
        synchronizer=stream_synchronizer,
        buffer_ready_event=audio_ready_evt,
        name="Audio_Capture_Process"
    )

    video_process.start()
    audio_process.start()

    # Release processes to start capturing
    stream_synchronizer.set()

    # # 3. Instantiate Engine
    detector = RealTimeAdDetectorEngine(
        model_path="ad_detector_fp16.tflite",
        sequence_length=10,
        video_frames_per_audio=6,
        trigger_threshold=0.610,
        release_threshold=0.290,
        history_window=6
    )

    SAMPLE_INTERVAL = 0.160  # 160ms sampling cadence
    last_sample_time = time.perf_counter()
    frames_buffered = 0

    print("[Main Engine] Warm-up phase: Waiting for 33 shared frames to populate...")
    warmed_up = False
    
    try:
        while True:
            current_time = time.perf_counter()
            elapsed_time = current_time - last_sample_time

            if elapsed_time  >= SAMPLE_INTERVAL:
                last_sample_time += SAMPLE_INTERVAL

                # Main Loop Warm-Up Check:
                if not warmed_up:
                    if video_ready_evt.is_set() and audio_ready_evt.is_set():
                        warmed_up = True
                        print("\033[32m[Main Engine] Ring buffers populated. Pipeline live!\033[0m")

                if warmed_up:
                    prob, is_ad = detector.predict(
                        shared_video_ring=shared_video_ring,
                        video_write_head=video_write_head,
                        shared_audio_ring=shared_audio_ring,
                        audio_write_head=audio_write_head
                    )

                    print(prob)
                    # status = "COMMERCIAL" if is_ad else "CONTENT"
                    # print(f"[{datetime.now().strftime('%H:%M:%S.%f')[:-3]}] Status: {status} | Prob: {prob:.3f}", end="\r")

            time.sleep(0.005)  # Relieve CPU spinning between ticks

    except KeyboardInterrupt:
        print("\nShutting down pipeline...")
    finally:
        # Cleanup processes and shared memory handles
        video_process.terminate()
        audio_process.terminate()
        video_process.join()
        audio_process.join()

        video_shm.close()
        audio_shm.close()
        video_shm.unlink()
        audio_shm.unlink()
        print("Shared memory unlinked and processes terminated successfully.")


if __name__ == "__main__":
    main()
