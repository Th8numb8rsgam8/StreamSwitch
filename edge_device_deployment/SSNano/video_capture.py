import time
import cv2
import multiprocessing as mp
from multiprocessing import shared_memory
import numpy as np

class VideoCaptureProcess(mp.Process):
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
            print(f'''
\033[31m [VideoProcess] Error: Unable to open capture index {self.video_device_index} \033[0m''')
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

                    # with self.write_head.get_lock():
                    self.write_head.value = current_idx
                    current_idx = (current_idx + 1) % self.num_frames

                    if not self.buffer_ready_event.is_set():
                        if current_idx == (self.num_frames - 1):
                            self.buffer_ready_event.set()
            else:
                # Flush OS/V4L2 hardware driver buffer so we never decode stale cached frames
                cap.grab()
                time.sleep(0.002)
