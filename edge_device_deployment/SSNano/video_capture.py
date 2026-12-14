import time
import signal
from pathlib import Path
# import subprocess
import cv2
import multiprocessing as mp
from multiprocessing import shared_memory
import numpy as np


class VideoCaptureProcess(mp.Process):

    def __init__(
        self,
        write_head,
        audio_write_head,
        deposit_name,
        frame_shape=(224, 224, 3),
        num_frames=33,
        start_barrier=None,
        frame_trigger_event=None,
        buffer_ready_event=None,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.write_head = write_head
        self.audio_write_head = audio_write_head
        self.deposit_name = deposit_name
        self.target_shape = frame_shape
        self.num_frames = num_frames
        self.start_barrier = start_barrier
        self.frame_trigger_event = frame_trigger_event
        self.buffer_ready_event = buffer_ready_event

    def _probe_video_capture_devices(self):

        v4l2_by_id = Path("/dev/v4l/by-id")
        if not v4l2_by_id.exists():
            return []
        return [str(entry) for entry in sorted(v4l2_by_id.iterdir())]

    def run(self):
        running = True

        def _handle_stop(signum, frame):
            nonlocal running
            running = False

        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)

        shm = None
        ring_buffer = None
        cap = None

        try:
            # Attach to shared memory ring buffer
            shm = shared_memory.SharedMemory(name=self.deposit_name)
            ring_buffer = np.ndarray(
                (self.num_frames, *self.target_shape), 
                dtype=np.uint8, 
                buffer=shm.buf
            )

            video_devices = self._probe_video_capture_devices()
            if not video_devices:
                print("[VideoProcess] No video capture devices detected... exiting!")
                return

            # Open hardware camera device
            for dev in video_devices:
                candidate = cv2.VideoCapture(dev)
                if candidate.isOpened():
                    cap = candidate
                    print(f"Video capture device {dev} successfully opened!")
                    break
                candidate.release()
                print(f'''\033[31m [VideoProcess] Error: Unable to open capture index {dev} \033[0m''')

            if cap is None or not cap.isOpened():
                print("Failed to open all available video capture devices... exiting!")
                return

            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Temporary buffer for full-res capture to avoid dynamic memory allocation
            raw_frame = np.empty((480, 640, 3), dtype=np.uint8)

            # Warm-up camera sensor
            for _ in range(5):
                cap.grab()

            if self.start_barrier is not None:
                self.start_barrier.wait()

            # Discard any trigger fired before both processes cleared the barrier
            if self.frame_trigger_event is not None:
                self.frame_trigger_event.clear()

            current_idx = 0
        
            while running:

                # Continuously drain V4L2 kernel queue so freshest frame is always staged
                if not cap.grab():
                    continue

                # Only decode & commit when AudioCaptureProcess ticks at the 160ms boundary
                if self.frame_trigger_event is not None and self.frame_trigger_event.is_set():
                    self.frame_trigger_event.clear()

                    # Lock video slot index directly to the audio slot that just triggered
                    if self.audio_write_head is not None:
                        current_idx = self.audio_write_head.value

                    ret, _ = cap.retrieve(raw_frame)
                    if ret:
                        # Resize into shared memory slot (224, 224, 3) in background thread
                        cv2.resize(
                            raw_frame, 
                            (self.target_shape[1], self.target_shape[0]), 
                            dst=ring_buffer[current_idx], 
                            interpolation=cv2.INTER_AREA
                        )

                        self.write_head.value = current_idx
                        # current_idx = (current_idx + 1) % self.num_frames

                        if not self.buffer_ready_event.is_set() and current_idx == (self.num_frames - 1):
                            self.buffer_ready_event.set()
        finally:
            if cap is not None:
                cap.release()
            if shm is not None:
                ring_buffer = None
                shm.close()
