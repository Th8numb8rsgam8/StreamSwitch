import sys, os
import shutil
import subprocess
import cv2
import argparse
import moviepy as mp
from pathlib import Path

cli_parser = argparse.ArgumentParser(prog="Raw Stream Processor")
cli_parser.add_argument(
    "video_hash",
    metavar="video hash",
    type=str)
cli_parser.add_argument(
    "--no-clip",
    dest="clip_video",
    action="store_false")

cli_args = vars(cli_parser.parse_args())

S3_BUCKET_NAME = "streamswitch-training-data"

result = subprocess.run(f'aws s3 cp s3://{S3_BUCKET_NAME}/{cli_args["video_hash"]}/video.mp4 video.mp4', shell=True)

if result.returncode == 0:
    print(f'{cli_args["video_hash"]} RAW STREAM MP4 FILE DOWNLOAD SUCCESS!')
else:
    print(f'{cli_args["video_hash"]} RAW STREAM MP4 FILE DOWNLOAD FAILED!')
    sys.exit(1)

if cli_args["clip_video"]:
    while True:
        try:
            with mp.VideoFileClip("video.mp4") as video:
                start_time, end_time = input("Enter time range: ").split()
                clipped_video = video.subclipped(start_time, end_time)
                clipped_video.write_videofile("clipped_video.mp4", codec="libx264", audio_codec="aac")
            os.replace("clipped_video.mp4", "video.mp4") 
            break
        except ValueError:
            print("Invalid time range input!")

base_path = Path(os.getcwd())
image_frames = base_path.joinpath("video_frames")
if image_frames.exists():
    shutil.rmtree(image_frames)
image_frames.mkdir(exist_ok=True)

cap = cv2.VideoCapture("video.mp4")

if not cap.isOpened():
    print(f"Could not open processed video!")
    sys.exit(1)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)

frame_num = 0
while True:

    ret, frame = cap.read()

    if not ret:
        print("Finished reading frames.")
        break

    jpeg_file = image_frames.joinpath(image_frames, f"frame_{frame_num}.jpg")
    cv2.imwrite(jpeg_file, frame)

    if frame_num % 100 == 0: 
        print(f"Frame {frame_num} saved of {total_frames}.")
      
    frame_num += 1

cap.release()