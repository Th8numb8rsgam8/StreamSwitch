import sys
import time
import signal
from pathlib import Path
import multiprocessing as mp
from multiprocessing import shared_memory
import numpy as np
from SSNano import (
    VideoCaptureProcess, 
    AudioCaptureProcess, 
    AcceleratedRealTimeAdDetectorEngine
)



if __name__ == "__main__":

    mp.set_start_method("spawn", force=True)
    mp.freeze_support()

    VIDEO_FRAME_SHAPE = (224, 224, 3)
    NUM_VIDEO_FRAMES = 33

   # Constants
    AUDIO_CHUNK_SIZE = 2560   # 160ms chunk at 16kHz
    NUM_AUDIO_CHUNKS = 33     # 33 chunks * 2560 = 84,480 samples (~5.28s context window)
    NUM_AUDIO_CHANNELS = 2

    # 1. Allocate Shared Memory Buffers
    video_buf_shape = (NUM_VIDEO_FRAMES, *VIDEO_FRAME_SHAPE)
    audio_buf_shape = (NUM_AUDIO_CHUNKS, AUDIO_CHUNK_SIZE, NUM_AUDIO_CHANNELS)

    # Clear out stale shm blocks due to a bad previous crash
    for shm_name in ("psm_video", "psm_audio"):
        try:
            existing_shm = shared_memory.SharedMemory(name=shm_name)
            existing_shm.close()
            existing_shm.unlink()
        except FileNotFoundError:
            pass

    video_shm = None
    audio_shm = None
    shared_video_ring = None
    shared_audio_ring = None
    video_process = None
    audio_process = None

    running = True

    def _handle_sigterm(signum, frame):
        global running
        print(f"\n[Main Engine] Caught signal {signum} (SIGTERM). Initiating clean shutdown...")
        running = False

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        video_shm = shared_memory.SharedMemory(
            name="psm_video",
            create=True, 
            size=int(np.prod(video_buf_shape) * np.uint8().itemsize)
        )

        audio_shm = shared_memory.SharedMemory(
            name="psm_audio",
            create=True, 
            size=int(np.prod(audio_buf_shape) * np.int16().itemsize)
        )

        # Shared views in the main process
        shared_video_ring = np.ndarray(
            video_buf_shape, 
            dtype=np.uint8, 
            buffer=video_shm.buf
        )

        shared_audio_ring = np.ndarray(
            audio_buf_shape, 
            dtype=np.int16, 
            buffer=audio_shm.buf
        )

        # Atomic write head counters
        video_write_head = mp.RawValue('i', 0)
        audio_write_head = mp.RawValue('i', 0)

        video_ready_evt = mp.Event()
        audio_ready_evt = mp.Event()

        # Synchronization primitives across Main Engine, Video, Audio processes
        start_barrier = mp.Barrier(3)
        frame_trigger_event = mp.Event()

        # Launch Subprocesses
        video_process = VideoCaptureProcess(
            write_head=video_write_head,
            audio_write_head=audio_write_head,
            deposit_name=video_shm.name,
            frame_shape=VIDEO_FRAME_SHAPE,
            num_frames=NUM_VIDEO_FRAMES,
            start_barrier=start_barrier,
            frame_trigger_event=frame_trigger_event,
            buffer_ready_event=video_ready_evt,
            name="Video Capture Process"
        )

        audio_process = AudioCaptureProcess(
            write_head=audio_write_head,
            deposit_name=audio_shm.name,
            target_chunk=AUDIO_CHUNK_SIZE,
            channels=NUM_AUDIO_CHANNELS,
            num_chunks=NUM_AUDIO_CHUNKS,
            start_barrier=start_barrier,
            frame_trigger_event=frame_trigger_event,
            buffer_ready_event=audio_ready_evt,
            name="Audio Capture Process"
        )

        video_process.start()
        audio_process.start()

        start_barrier.wait()

        if "__compiled__" in globals():
            ad_detector_location = Path(sys.argv[0]).parent.parent.resolve()
        else:
            ad_detector_location = Path(__file__).parent.parent.joinpath("local_weights")

        s1_model = s2_model = s2b_model = s3_model = None
        for stage in ad_detector_location.rglob("stage*.tflite"):
            if "mobilenet" in stage.name:
                s1_model = stage
            elif "aggregator" in stage.name:
                s2_model = stage
            elif "yamnet" in stage.name:
                s2b_model = stage
            elif "classifier" in stage.name:
                s3_model = stage

        detector = AcceleratedRealTimeAdDetectorEngine(
            stage1_model_path=s1_model,
            stage2_model_path=s2_model,
            stage2b_model_path=s2b_model,
            stage3_model_path=s3_model,
        )

        SAMPLE_INTERVAL = 0.160  # 160ms sampling cadence
        last_sample_time = time.perf_counter()
        frames_buffered = 0

        print("[Main Engine] Warm-up phase: Waiting for 33 shared frames to populate...")
        warmed_up = False
    
        while running:
            current_time = time.perf_counter()
            elapsed_time = current_time - last_sample_time

            if elapsed_time  >= SAMPLE_INTERVAL:
                # Avoid catch-up tick bursts if inference or an external command stalled
                if elapsed_time > SAMPLE_INTERVAL * 2:
                    last_sample_time += SAMPLE_INTERVAL
                else:
                    last_sample_time += SAMPLE_INTERVAL

                # Main Loop Warm-Up Check:
                if not warmed_up:
                    if video_ready_evt.is_set() and audio_ready_evt.is_set():
                        warmed_up = True
                        print("\033[32m[Main Engine] Ring buffers populated. Pipeline live!\033[0m")

                if warmed_up:
                    print(f"Video {video_write_head.value} - Audio {audio_write_head.value}")
                    detector.predict(
                        shared_video_ring=shared_video_ring,
                        video_write_head=video_write_head,
                        shared_audio_ring=shared_audio_ring,
                        audio_write_head=audio_write_head
                    )

            time.sleep(0.025) # Relieve CPU spinning between ticks

    except KeyboardInterrupt:
        print("\nShutting down pipeline...")
    finally:

        detector.pause_mpv_playlist(True)

        # Cleanup processes and shared memory handles
        for proc in (video_process, audio_process):
            if proc is not None and proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
                if proc.is_alive():
                    print(f"[Warning] {proc.name} dit not exit cleanly; sending SIGKILL.")
                    proc.kill()
                    proc.join()

        # video_process.terminate()
        # audio_process.terminate()
        # video_process.join()
        # audio_process.join()

        # Release NumPy buffer views before claling shm.close() to prevent BufferError
        shared_video_ring = None
        shared_audio_ring = None

        # Close local SharedMemory file descriptors & unlink POSIX entries
        for shm in (video_shm, audio_shm):
            if shm is not None:
                try:
                    shm.close()
                except Exception as e:
                    print(f"Warning closing shm: {e}")

                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
                except Exception as e:
                    print(f"Warning unlinking shm {shm_name}: {e}")

        # video_shm.close()
        # audio_shm.close()
        # video_shm.unlink()
        # audio_shm.unlink()

        print("Shared memory unlinked and processes terminated successfully.")
