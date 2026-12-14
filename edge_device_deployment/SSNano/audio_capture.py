import signal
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
        start_barrier=None,
        frame_trigger_event=None,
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
        self.start_barrier = start_barrier
        self.frame_trigger_event = frame_trigger_event
        self.buffer_ready_event = buffer_ready_event

    def _probe_audio_device_index(self, p):

        capture_keyword = "USB"
        # p = pyaudio.PyAudio()
        device_count = p.get_device_count()
        
        for i in range(device_count):
            info = p.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0:
                device_name = info.get("name", "")
                if capture_keyword in device_name:
                    print(f"[Audio] Selected Device Index {i}: '{device_name}'")
                    return i

        raise RuntimeError("No USB audio capture device detected!")

    def run(self):

        running = True

        def _handle_stop(signum, frame):
            nonlocal running
            running = False

        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)

        shm = None
        ring_buffer = None
        p = None
        stream = None

        try:
            shm = shared_memory.SharedMemory(name=self.deposit_name)
            ring_buffer = np.ndarray(
                (self.num_chunks, self.target_chunk, self.channels),
                dtype=np.int16,
                buffer=shm.buf
            )

            p = pyaudio.PyAudio()
            audio_device_index = self._probe_audio_device_index(p)


            native_rate = 16000
            read_frames = self.target_chunk

            # Try native 16kHz first; fallback to 48kHz hardware capture
            try:
                stream = p.open(
                    format=pyaudio.paInt16,
                    channels=self.channels,
                    rate=16000,
                    input=True,
                    input_device_index=audio_device_index,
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
                    input_device_index=audio_device_index,
                    frames_per_buffer=read_frames
                )

            while stream.get_read_available() >= read_frames:
                stream.read(read_frames, exception_on_overflow=False)

            if self.start_barrier is not None:
                self.start_barrier.wait()

            current_idx = 0
            downsampled_scratch = np.empty((self.target_chunk, self.channels), dtype=np.int16)

            while running:

                # Block until 160ms of audio arrives from hardware ALSA driver
                data = stream.read(read_frames, exception_on_overflow=False)

                if self.frame_trigger_event is not None:
                    self.frame_trigger_event.set()

                numpy_data = np.frombuffer(data, dtype=np.int16).reshape(read_frames, self.channels)

                if native_rate == 48000:
                    # 3:1 Downsample: Pick every 3rd sample -> (2560, channels)
                    np.copyto(downsampled_scratch, numpy_data[::3])
                    ring_buffer[current_idx] = downsampled_scratch
                else:
                    ring_buffer[current_idx] = numpy_data

                # Update write head atomically
                self.write_head.value = current_idx

                if not self.buffer_ready_event.is_set():
                    if current_idx == (self.num_chunks - 1):
                        self.buffer_ready_event.set()
                current_idx = (current_idx + 1) % self.num_chunks
        finally:
            if stream is not None:
                stream.stop_stream()
                stream.close()
            if p is not None:
                p.terminate()
            if shm is not None:
                ring_buffer = None
                shm.close()
