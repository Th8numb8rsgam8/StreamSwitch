import os, sys
import argparse
import shutil
import cv2
import json
import subprocess
from pathlib import Path
import samplerate
import numpy as np
import scipy.io.wavfile as wavfile

import pdb

S3_BUCKET_NAME = "streamswitch-training-data"
AUDIO_SAMPLE_RATE = 16000
DATASET_GENERATION = 2

cli_parser = argparse.ArgumentParser(prog="Database Push")
cli_parser.add_argument(
    "video_hash",
    metavar="video hash",
    type=str)

cli_args = vars(cli_parser.parse_args())
video_hash = cli_args["video_hash"]

base_path = Path(os.getcwd())
image_frames = base_path.joinpath("video_frames")
metadata_file = base_path.joinpath("template.json")
training_data_dir = base_path.parent.joinpath("training_data", video_hash)
training_data_dir.mkdir(exist_ok=True)

audio_sample_rate = subprocess.run(
    f'ffprobe {base_path.joinpath("video.mp4")} -show_entries stream=sample_rate -select_streams a:0 -of compact=p=0:nk=1 -v 0',
    shell=True, capture_output=True, text=True)

result = subprocess.run(f'ffmpeg -i {base_path.joinpath("video.mp4")} -vn -acodec pcm_s16le -ar {int(audio_sample_rate.stdout)} -ac 2 audio.wav', shell=True)
sr, wav_audio = wavfile.read(base_path.joinpath("audio.wav"))
if wav_audio.dtype == np.int16:
    print(f"AUDIO IS INT16 data type")
    wav_audio = wav_audio.astype(np.float32) / 32768.0
else:
    wav_audio = wav_audio.astype(np.float32)
resampled_audio = samplerate.resample(wav_audio, AUDIO_SAMPLE_RATE / sr, converter_type='sinc_best')
wavfile.write("audio_16khz.wav", AUDIO_SAMPLE_RATE, (resampled_audio * 32767).astype(np.int16))

with open(metadata_file, "r") as f:
    metadata = json.load(f)
    metadata["audio_sample_rate"] = int(audio_sample_rate.stdout)
    metadata["total_audio_frames"] = wav_audio.shape[0]
    metadata["total_audio_frames_16khz"]  = resampled_audio.shape[0]
    metadata["dataset_generation"] =  DATASET_GENERATION
    
with open(metadata_file, "w") as f:
    json.dump(metadata, f, indent=4)

result = subprocess.run(f'aws s3 mv {image_frames} s3://{S3_BUCKET_NAME}/{video_hash}/video_frames --recursive', shell=True)
if result.returncode == 0:
    print(f"{video_hash} IMAGE FRAME UPLOAD SUCCESS!")

result = subprocess.run(f'aws s3 mv {base_path.joinpath("audio.wav")} s3://{S3_BUCKET_NAME}/{video_hash}/audio.wav', shell=True)
result = subprocess.run(f'aws s3 mv {base_path.joinpath("audio_16khz.wav")} s3://{S3_BUCKET_NAME}/{video_hash}/audio_16khz.wav', shell=True)
if result.returncode == 0:
    # print(f"{video_hash} AUDIO WAV FILE UPLOAD SUCCESS WITH SAMPLE RATE {int(audio_sample_rate.stdout)}!")
    print(f"{video_hash} AUDIO WAV FILES UPLOAD SUCCESS!")

result = subprocess.run(f'aws s3 mv {base_path.joinpath("video.mp4")} s3://streamswitch-training-data/{video_hash}/video.mp4', shell=True)
if result.returncode == 0:
    print(f"{video_hash} VIDEO FILE UPLOAD SUCCESS!")

result = subprocess.run(f'aws s3 cp {metadata_file} s3://streamswitch-training-data/{video_hash}/metadata.json', shell=True)
if result.returncode == 0:
    print(f"{video_hash} METADATA FILE UPLOAD SUCCESS!")

result = subprocess.run(f'aws s3 cp labels.npy s3://streamswitch-training-data/{video_hash}/labels.npy', shell=True)
if result.returncode == 0:
    print(f"{video_hash} LABELS FILE UPLOAD SUCCESS!")

shutil.copy(metadata_file, training_data_dir.joinpath("metadata.json"))
shutil.move("labels.npy", training_data_dir.joinpath("labels.npy"))
shutil.rmtree(image_frames)