import os, sys
import random
import shutil
import cv2
import json
import subprocess
from pathlib import Path
import samplerate
import numpy as np
import scipy.io.wavfile as wavfile

import pdb

base_path = Path(os.getcwd())
image_frames = base_path.joinpath("video_frames")
training_data = base_path.parent.joinpath("training_data")

result = subprocess.run("aws s3 ls s3://streamswitch-training-data", shell=True, capture_output=True, text=True)
video_hashes = result.stdout.replace(" ", "").replace("PRE", "").replace("/", "").split("\n")
video_hashes.pop()

AUDIO_SAMPLE_RATE = 16000

DATASET_GENERATION = 1
filtered_hashes = []
integer_dtype = 0
for video_hash in video_hashes:
    metadata_file = training_data.joinpath(video_hash, "metadata.json")
    # result = subprocess.run(f"aws s3 cp s3://streamswitch-training-data/{video_hash}/video.mp4 .", shell=True)
    # if result.returncode == 0:
    #     print(f"VIDEO {video_hash} DOWNLOAD SUCCESS")

    # audio_sample_rate = subprocess.run(
    #     f'ffprobe {base_path.joinpath("video.mp4")} -show_entries stream=sample_rate -select_streams a:0 -of compact=p=0:nk=1 -v 0',
    #     shell=True, capture_output=True, text=True)

    # result = subprocess.run(f"aws s3 cp s3://streamswitch-training-data/{video_hash}/audio.wav .", shell=True)
    # if result.returncode == 0:
    #     print(f"AUDIO {video_hash} DOWNLOAD SUCCESS")
    # sr, wav_audio = wavfile.read(base_path.joinpath("audio.wav"))
    # if wav_audio.dtype == np.int16:
    #     integer_dtype += 1
    #     print(f"AUDIO IS INT16 data type: {integer_dtype}")
    #     wav_audio = wav_audio.astype(np.float32) / 32768.0
    # else:
    #     wav_audio = wav_audio.astype(np.float32)
    # resampled_audio = samplerate.resample(wav_audio, AUDIO_SAMPLE_RATE / sr, converter_type='sinc_best')
    # wavfile.write("audio_16khz.wav", AUDIO_SAMPLE_RATE, (resampled_audio * 32767).astype(np.int16))

    with open(metadata_file, "r") as f:
        metadata = json.load(f)
        if metadata["dataset_generation"] == 2:
            filtered_hashes.append(video_hash)
        # metadata["audio_sample_rate"] = int(audio_sample_rate.stdout)
        # metadata["total_audio_frames"] = wav_audio.shape[0]
        # metadata["total_audio_frames_16khz"]  = resampled_audio.shape[0]
        # metadata["dataset_generation"] =  DATASET_GENERATION
        # if video_hash in validation_set:
        #     metadata["set_type"] = "validation_set"
        # else:
        #     metadata["set_type"] = "training_set"
    
    # with open(metadata_file, "w") as f:
    #     json.dump(metadata, f, indent=4)

    # if image_frames.exists():
    #     shutil.rmtree(image_frames)
    # image_frames.mkdir(exist_ok=True)

    # cap = cv2.VideoCapture(base_path.joinpath("video.mp4"))
    # if not cap.isOpened():
    #     print(f"Could not open processed video!")
    #     sys.exit(1)

    # total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # fps = cap.get(cv2.CAP_PROP_FPS)

    # frame_num = 0
    # while True:

    #     ret, frame = cap.read()

    #     if not ret:
    #         print("Finished reading frames.")
    #         break

    #     jpeg_file = image_frames.joinpath(f"frame_{frame_num}.jpg")
    #     cv2.imwrite(jpeg_file, frame)

    #     if frame_num % 100 == 0: 
    #         print(f"Frame {frame_num} saved of {total_frames}.")
    #       
    #     frame_num += 1
    # cap.release()

    # result = subprocess.run(f"aws s3 mv {image_frames} s3://streamswitch-training-data/{video_hash}/video_frames --recursive", shell=True)
    # if result.returncode == 0:
    #     print(f"{video_hash} IMAGE FRAME UPLOAD SUCCESS!")

    # result = subprocess.run(f'ffmpeg -i {base_path.joinpath("video.mp4")} -vn -acodec pcm_s16le -ar {int(audio_sample_rate.stdout)} -ac 2 audio.wav', shell=True)
    # result = subprocess.run(f'aws s3 mv {base_path.joinpath("audio.wav")} s3://streamswitch-training-data/{video_hash}/audio.wav', shell=True)
    # result = subprocess.run(f'aws s3 mv {base_path.joinpath("audio_16khz.wav")} s3://streamswitch-training-data/{video_hash}/audio_16khz.wav', shell=True)
    # if result.returncode == 0:
    #     # print(f"{video_hash} AUDIO WAV FILE UPLOAD SUCCESS WITH SAMPLE RATE {int(audio_sample_rate.stdout)}!")
    #     print(f"{video_hash} AUDIO WAV FILE UPLOAD SUCCESS!")

    # result = subprocess.run(f'aws s3 cp {metadata_file} s3://streamswitch-training-data/{video_hash}/metadata.json', shell=True)
    # if result.returncode == 0:
    #     print(f"{video_hash} METADATA FILE UPLOAD SUCCESS!")

    # os.remove(base_path.joinpath("audio.wav"))

random.shuffle(filtered_hashes)
training_set = filtered_hashes[:124]
validation_set = filtered_hashes[124:]

for video_hash in training_set:
    metadata_file = training_data.joinpath(video_hash, "metadata.json")

    with open(metadata_file, "r") as f:
        metadata = json.load(f)
        metadata["set_type"] = "training_set"
        # if video_hash in validation_set:
        #     metadata["set_type"] = "validation_set"
        # else:
        #     metadata["set_type"] = "training_set"

    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=4)

    result = subprocess.run(f'aws s3 cp {metadata_file} s3://streamswitch-training-data/{video_hash}/metadata.json', shell=True)
    if result.returncode == 0:
        print(f"{video_hash} METADATA FILE UPLOAD SUCCESS!")

for video_hash in validation_set:
    metadata_file = training_data.joinpath(video_hash, "metadata.json")

    with open(metadata_file, "r") as f:
        metadata = json.load(f)
        metadata["set_type"] = "validation_set"
        # if video_hash in validation_set:
        #     metadata["set_type"] = "validation_set"
        # else:
        #     metadata["set_type"] = "training_set"

    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=4)

    result = subprocess.run(f'aws s3 cp {metadata_file} s3://streamswitch-training-data/{video_hash}/metadata.json', shell=True)
    if result.returncode == 0:
        print(f"{video_hash} METADATA FILE UPLOAD SUCCESS!")