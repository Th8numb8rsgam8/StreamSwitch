import multiprocessing as mp
from multiprocessing import shared_memory
import numpy as np
import pyaudio

class AudioCaptureProcess(mp.Process):

    def __init__(
        self,
        write_head,
        deposit_name,
        target_chunk=2560,       # Downsampled output samples at 16kHz
        channels=2,
        num_chunks=33,
        synchronizer=None,
        buffer_ready_event=None,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.audio_device_index = self._probe_audio_device_index()
        self.write_head = write_head
        self.deposit_name = deposit_name
        self.target_chunk = target_chunk  # 2560 samples @ 16kHz = 160ms
        self.channels = channels
        self.num_chunks = num_chunks
        self.synchronizer = synchronizer
        self.buffer_ready_event = buffer_ready_event

    def _probe_audio_device_index(self):

        capture_keyword = "USB"
        p = pyaudio.PyAudio()
        device_count = p.get_device_count()
        
        for i in range(device_count):
            info = p.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0:
                device_name = info.get("name", "")
                if capture_keyword in device_name:
                    print(f"[Audio] Selected Device Index {i}: '{device_name}'")
                    return i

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

        downsampled_scratch = np.empty((self.target_chunk, self.channels), dtype=np.int16)

        try:
            while True:

                # Block until 160ms of audio arrives from hardware ALSA driver
                data = stream.read(read_frames, exception_on_overflow=False)
                numpy_data = np.frombuffer(data, dtype=np.int16).reshape(read_frames, self.channels)

                if native_rate == 48000:
                    # 3:1 Downsample: Pick every 3rd sample -> (2560, channels)
                    # ring_buffer[current_idx] = numpy_data[::3]
                    np.copyto(downsampled_scratch, numpy_data[::3])
                    ring_buffer[current_idx] = downsampled_scratch
                else:
                    ring_buffer[current_idx] = numpy_data

                # Update write head atomically
                # with self.write_head.get_lock():
                self.write_head.value = current_idx

                current_idx = (current_idx + 1) % self.num_chunks
                if not self.buffer_ready_event.is_set():
                    if current_idx == (self.num_chunks - 1):
                        self.buffer_ready_event.set()
        finally:
            stream.stop_stream()
            streamm.close()
            p.terminate()
