import os
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
from tabulate import tabulate

import pdb

data = pd.DataFrame(
    data = [[0, 0], [0, 0], [0, 0], [0, 0]],
    columns=["Training Set", "Validation Set"],
    index=["Transitions", "Instant Transitions", "Total Ad Frames", "Total Content Frames"])

training_data_dir = Path(os.getcwd()).parent.joinpath("training_data")
metadata_files = [item for item in training_data_dir.rglob("*.json")]

total_time = 0
total_ad_frames = 0
total_content_frames = 0
total_transition_frames = 0
for metadata_file in metadata_files:
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)
        # if metadata["dataset_generation"] == 1:
        total_ad_frames += metadata["total_ad_frames"]
        total_content_frames += metadata["total_content_frames"]
        total_transition_frames += len(metadata["transitions"])

        content_length = metadata["content"]["length"]
        try:
            parsed_time = datetime.strptime(content_length, "%H:%M:%S.%f")
        except ValueError as e:
            parsed_time = datetime.strptime(content_length, "%H:%M:%S")
        num_seconds = parsed_time.hour * 3600 + parsed_time.minute * 60 + parsed_time.second
        total_time += num_seconds

        # detail = metadata["content"]["detail"]
        # if f"{detail} Ad Frames" not in data.index:
        #     data.loc[f'{detail} Ad Frames'] = [0, 0]
        # if f"{detail} Content Frames" not in data.index:
        #     data.loc[f'{detail} Content Frames'] = [0, 0]

        # if metadata["set_type"] == "training_set":
        #     data.loc["Transitions", "Training Set"] +=  len(metadata["transitions"])
        #     data.loc["Instant Transitions", "Training Set"] +=  len(metadata["instant_transitions"])
        #     data.loc["Total Ad Frames", "Training Set"] +=  metadata["total_ad_frames"]
        #     data.loc["Total Content Frames", "Training Set"] +=  metadata["total_content_frames"]
        #     data.loc[f'{detail} Ad Frames', "Training Set"] += metadata["total_ad_frames"]
        #     data.loc[f'{detail} Content Frames', "Training Set"] += metadata["total_content_frames"]
        # elif metadata["set_type"] == "validation_set":
        #     data.loc["Transitions", "Validation Set"] +=  len(metadata["transitions"])
        #     data.loc["Instant Transitions", "Validation Set"] +=  len(metadata["instant_transitions"])
        #     data.loc["Total Ad Frames", "Validation Set"] +=  metadata["total_ad_frames"]
        #     data.loc["Total Content Frames", "Validation Set"] +=  metadata["total_content_frames"]
        #     data.loc[f'{detail} Ad Frames', "Validation Set"] += metadata["total_ad_frames"]
        #     data.loc[f'{detail} Content Frames', "Validation Set"] += metadata["total_content_frames"]

# print(tabulate(data, headers='keys', tablefmt='grid', showindex=True))
total_frames = total_ad_frames + total_content_frames + total_transition_frames

hours_decimal = total_time / 3600
hours = int(hours_decimal)
minutes_decimal = (hours_decimal - hours) * 60
minutes = int(minutes_decimal)
seconds_decimal = (minutes_decimal - minutes) * 60
seconds = int(seconds_decimal)
milliseconds = int((seconds_decimal - seconds) * 1000)
formatted_time = f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
print(f"Total hours of data collected: {formatted_time}")
print(f'''
    AD FRAMES {round(100 * total_ad_frames / total_frames, 1)}%,
    CONTENT FRAMES {round(100 * total_content_frames / total_frames, 1)}%,
    TRANSITION FRAMES {round(100 * total_transition_frames / total_frames, 1)}%
''')