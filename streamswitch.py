import os, sys
import time
import random
import json
import subprocess
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import plot_model
from tensorflow.python.platform import build_info as tf_build_info
from data_generation_parallel import ParallelFrameGenerator
from ad_detector_nn import AdDetectorNN
from training_utils.model_callbacks import *
from training_utils.loss_functions import SparseCategoricalFocalLoss

import pdb

result = subprocess.run("dpkg -l | grep nccl", shell=True, capture_output=True, text=True)
print(f"RESULT: {result.stdout}")

result = subprocess.run("nvcc --version", shell=True, capture_output=True, text=True)
print(f"NVCC VERSION: {result.stdout}")

result = subprocess.run("nvidia-smi", shell=True, capture_output=True, text=True)
print(f"NVIDIA Driver Version: {result.stdout}")

print(f'CuDNN VERSION {tf_build_info.build_info["cudnn_version"]}')
print(f'CUDA VERSION {tf_build_info.build_info["cuda_version"]}')
# sys.exit(0)

################################################################################

# tf.config.run_functions_eagerly(True)
# tf.data.experimental.enable_debug_mode()
# tf.debugging.set_log_device_placement(True)

tf.keras.mixed_precision.set_global_policy('mixed_float16')

physical_devices = tf.config.list_physical_devices("GPU")
print(f'NUM GPUs AVAILABLE: {len(physical_devices)}')
if len(physical_devices) > 0:
    for dev in physical_devices:
        tf.config.experimental.set_memory_growth(dev, True)

# base_path = Path(os.getcwd())
# training_data = base_path.joinpath("training_data")
# local_weights_dir = base_path.joinpath("local_weights")
# mobilenet_dir = local_weights_dir.joinpath("mobilenet")
# yamnet_dir = local_weights_dir.joinpath("yamnet")

model_dir = Path(os.environ["SM_MODEL_DIR"])
training_data_root_dir = Path(os.environ["SM_CHANNEL_TRAIN"])
output_dir = Path(os.environ["SM_OUTPUT_DIR"])
local_weights_dir = Path(os.environ["SM_CHANNEL_MODEL_WEIGHTS"])
tensorboard_log_dir = output_dir.joinpath("tensorboard")
CHECKPOINT_DIR = model_dir.parent.joinpath("checkpoints")
CHECKPOINT_FILE_NAME = "S2A2_6.weights.h5"

# Configuration
NUM_CLASSES = 3
SEQUENCE_LENGTH = 10
BATCH_SIZE = 16
IMG_SIZE = (224, 224, 3) # Height, Width, Channels
VIDEO_FRAMES_PER_AUDIO_STEP = 6
# AUDIO_FRAME_SHAPE = (104, 26, 2) # Frames, Cepstral Coefficients, Channels
SAMPLES_PER_VIDEO = 16

LOCAL_MOBILENET = "mobilenet_v3_small.weights.h5"
LOCAL_YAMNET = "yamnet_v1.tar.gz"

# TRAINING_DATA_PROPORTION = 0.8
# VALIDATION_DATA_PROPORTION = 0.2
# VIDEO_PATHS = [
#     str(training_data.joinpath("3bae685d-92b9-4962-8f9d-49a374d95fd8").absolute()), 
#     str(training_data.joinpath("0c31d716-ef7e-4912-8661-e5d03e8150bd").absolute()), 
#     str(training_data.joinpath("0035e03a-2365-4bc7-920e-630050a93e2e").absolute()), 
#     str(training_data.joinpath("023d93ac-cbe0-47aa-a91c-06b3d8889e2c").absolute())]
# VIDEO_PATHS = [training_data.joinpath("0035e03a-2365-4bc7-920e-630050a93e2e").absolute(), training_data.joinpath("023d93ac-cbe0-47aa-a91c-06b3d8889e2c").absolute()]
VIDEO_PATHS = [str(d) for d in training_data_root_dir.joinpath("streamswitch_fsx").iterdir()]

# random.seed(72)
# random.shuffle(VIDEO_PATHS)
# SAMPLES = list(np.repeat(VIDEO_PATHS, SAMPLES_PER_VIDEO))

# TRAINING_SAMPLE_SIZE = int(TRAINING_DATA_PROPORTION * len(SAMPLES))

video_frame_counts = []
audio_frame_counts = []
labels_data = []
transitions = []
instant_transitions = []
video_detail = []
video_channel = []
training_video_paths = []
validation_video_paths = []
for path in VIDEO_PATHS:
    label_array = np.load(Path(path).joinpath("labels.npy"))
    labels_data.append(label_array)

    with open(Path(path).joinpath("metadata.json"), "r") as f:
        metadata = json.load(f)
        video_channel.append(metadata["channel"])
        video_detail.append(metadata["content"]["detail"])
        video_frame_counts.append(metadata["total_video_frames"])
        audio_frame_counts.append(metadata["total_audio_frames_16khz"])
        transitions.append(metadata["transitions"])
        instant_transitions.append(metadata["instant_transitions"])
        if metadata["set_type"] == "training_set":
            training_video_paths.append(path)
        elif metadata["set_type"] == "validation_set":
            validation_video_paths.append(path)

video_channel_table = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(tf.constant(VIDEO_PATHS), tf.constant(video_channel)),
    default_value="unknown")

video_detail_table = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(tf.constant(VIDEO_PATHS), tf.constant(video_detail)),
    default_value="unknown")

video_frame_count_table = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(tf.constant(VIDEO_PATHS), tf.constant(video_frame_counts, dtype=tf.int32)),
    default_value=-1)

audio_frame_count_table = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(tf.constant(VIDEO_PATHS), tf.constant(audio_frame_counts)),
    default_value=-1)

video_index_tbl = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(VIDEO_PATHS, tf.range(len(VIDEO_PATHS))),
    default_value=-1)

ragged_labels_data = tf.ragged.constant(labels_data)
ragged_transitions_data = tf.ragged.constant(transitions)
ragged_instant_transitions_data = tf.ragged.constant(instant_transitions)

frame_generator = ParallelFrameGenerator(
    video_index_table=video_index_tbl,
    ragged_labels_data=ragged_labels_data,
    ragged_transitions_data=ragged_transitions_data,
    ragged_instant_transitions_data=ragged_instant_transitions_data,
    video_frame_count_table=video_frame_count_table,
    audio_frame_count_table=audio_frame_count_table,
    video_channel_table=video_channel_table,
    video_detail_table=video_detail_table,
    sequence_length=SEQUENCE_LENGTH, 
    video_frames_per_audio=VIDEO_FRAMES_PER_AUDIO_STEP,
    target_shape=IMG_SIZE[:2],
    num_classes=NUM_CLASSES)

training_samples = list(np.repeat(training_video_paths, SAMPLES_PER_VIDEO))
validation_samples = list(np.repeat(validation_video_paths, SAMPLES_PER_VIDEO))

print(f"NUM TRAINING VIDEO FILES {len(training_video_paths)}")
print(f"NUM VALIDATION VIDEO FILES {len(validation_video_paths)}")
print(f"NUM TRAINING SAMPLES: {len(training_samples)} - STEPS PER EPOCH: {int(len(training_samples) // BATCH_SIZE)}")
print(f"NUM VALIDATION SAMPLES: {len(validation_samples)}")

random.shuffle(training_samples)
train_ds = tf.data.Dataset.from_tensor_slices(training_samples)
train_ds = train_ds.map(frame_generator.get_frame, num_parallel_calls=tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices(validation_samples)
val_ds = val_ds.map(frame_generator.get_frame, num_parallel_calls=tf.data.AUTOTUNE)

train_ds = train_ds.batch(BATCH_SIZE).repeat().prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

################################################################################

# # Instantiate the generator
# frame_generator = AdFrameGenerator(
#     video_paths=VIDEO_PATHS,
#     samples_per_video=SAMPLES_PER_VIDEO,
#     sequence_length=SEQUENCE_LENGTH,
#     target_shape=IMG_SIZE[:2])
# 
# # Create the dataset
# output_signature = (
#     (
#         tf.TensorSpec(shape=(SEQUENCE_LENGTH, *IMG_SIZE), dtype=tf.float32),
#         tf.TensorSpec(shape=(2 * AdFrameGenerator.NUM_CEPSTRAL_COEFFS, AdFrameGenerator.NUM_CEPSTRAL_FRAMES, 1), dtype=tf.float32)
#     ),
#     tf.TensorSpec(shape=(), dtype=tf.uint8)
# )
# 
# dataset = tf.data.Dataset.from_generator(
#     frame_generator,
#     output_signature=output_signature
# )

################################################################################

# model = AdDetectorNN(SEQUENCE_LENGTH, IMG_SIZE, VIDEO_FRAMES_PER_AUDIO_STEP, NUM_CLASSES)

# dummy_audio = np.zeros((BATCH_SIZE, 84480), dtype=np.float32)
# dummy_video = np.zeros((BATCH_SIZE, SEQUENCE_LENGTH * VIDEO_FRAMES_PER_AUDIO_STEP, *IMG_SIZE), dtype=np.float32)
# _ = model([dummy_audio, dummy_video])
# plot_model(
#     model, 
#     to_file=base_path.joinpath("ad_detector.png"), 
#     expand_nested=True, 
#     show_shapes=True, 
#     show_layer_names=True)

# optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4, clipnorm=1.0)
# loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
# model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
# tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=output_dir.joinpath("tensorboard"), update_freq='batch', write_graph=True)
# model.fit(train_ds, validation_data=val_ds, epochs=2, steps_per_epoch=TRAINING_SAMPLE_SIZE // BATCH_SIZE)

################################################################################

# strategy = tf.distribute.MirroredStrategy(
#     # cross_device_ops=tf.distribute.HierarchicalCopyAllReduce()
# )
# print(f"Number devices: {strategy.num_replicas_in_sync}")

tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=tensorboard_log_dir.joinpath("scalars"),
        update_freq='batch', 
        write_graph=True)

tf.debugging.experimental.enable_dump_debug_info(
    dump_root=str(tensorboard_log_dir.joinpath("tfdbg2_logdir")),
    tensor_debug_mode="FULL_HEALTH"
)

# with strategy.scope():

    # if not CHECKPOINT_DIR.joinpath(CHECKPOINT_FILE_NAME).exists():
model = AdDetectorNN(
    SEQUENCE_LENGTH, 
    IMG_SIZE, 
    VIDEO_FRAMES_PER_AUDIO_STEP, 
    NUM_CLASSES,
    # local_weights_dir.joinpath(LOCAL_MOBILENET),
    # local_weights_dir.joinpath(LOCAL_YAMNET)
)

dummy_audio = tf.zeros((1, model._SEQ_LEN, model._params.patch_frames, model._params.patch_bands))
dummy_video = tf.zeros((1, model._VIDEO_YAMNET_SEQUENCE, *model._VIDEO_FRAME_SHAPE))
_ = model([dummy_audio, dummy_video])
model.load_weights(CHECKPOINT_DIR.joinpath(CHECKPOINT_FILE_NAME))

# writer = tf.summary.create_file_writer(str(tensorboard_log_dir))
# confusion_matrix_generator = TensorboardConfusionMatrix(model, val_ds)
# confusion_matrix_generator.create_confusion_matrix(1, writer)
# misclassifications = confusion_matrix_generator.misclassifications
# misclassifications.to_csv(
#     tensorboard_log_dir.joinpath(f"misclassifications_epoch_{1}.csv"), index=False
# )
# sys.exit(0)

    # else:
    #     print("LOADING MODEL CHECKPOINT...")
    #     model = tf.keras.models.load_model(CHECKPOINT_DIR.joinpath(CHECKPOINT_FILE_NAME))

# mobilenet_top_layers = [layer.name for layer in model.NeuralNet.get_layer("time_distributed_mobile_net").mobilenet.layers[-19:]]
# for layer_name in mobilenet_top_layers:
#     if not layer_name.endswith("_bn"):
#         model.NeuralNet.get_layer("time_distributed_mobile_net").mobilenet.get_layer(layer_name).trainable = True

# yamnet_top_layers = [layer.name for layer in model.NeuralNet.get_layer("YAMNet_Native").layers[-7:]]
# for layer_name in yamnet_top_layers:
#     if not layer_name.endswith("_bn"):
#         model.NeuralNet.get_layer("YAMNet_Native").get_layer(layer_name).trainable = True

# initial_lr = 5e-4
# lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
#     initial_learning_rate=initial_lr,
#     decay_steps=10 * (len(training_samples) // BATCH_SIZE),
#     alpha=0.01
# )
optimizer = tf.keras.optimizers.Adam(learning_rate=3.2e-4)
model.compile(optimizer=optimizer, loss=SparseCategoricalFocalLoss(gamma=2.0, from_logits=False), jit_compile=False)

model.fit(
    train_ds, 
    validation_data=val_ds, 
    epochs=10, 
    steps_per_epoch=len(training_samples) // BATCH_SIZE, 
    callbacks=[
        tensorboard_callback, 
        create_checkpoint_callback("S2A2_6_v2.weights.h5"),
        create_lr_reduction_callback(),
        create_early_stopping_callback(),
        EpochMisclassificationLogger(log_dir=str(tensorboard_log_dir), val_dataset=val_ds, write_on_epoch=[10])
    ]
)

# for data, label in train_ds:
#     audio_sequence, video_sequence = data
#     pdb.set_trace()
#     with tf.GradientTape() as tape:

#         output = model(data, training=True)
#         loss_value = loss_fn(label, output)

#     grads = tape.gradient(loss_value, model.trainable_weights)
#     optimizer.apply_gradients((zip(grads, model.trainable_weights)))