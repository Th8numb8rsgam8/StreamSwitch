import sys
import time
import tempfile
import tarfile
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
# import matplotlib.pyplot as plt
import csv
# import ai_edge_litert.interpreter as tflite
from yamnet_architecture import YAMNetArchitecture

sys.path.append(str(Path(__file__).parent.parent.joinpath("yamnet_official")))
from features import waveform_to_log_mel_spectrogram_patches, pad_waveform, pad_waveform_free
from params import Params

import pdb

# yamnet_tflite_location = Path(__file__).parent.parent.joinpath("local_weights", "yamnet_tflite", "yamnet_tflite.tar.gz")
# with tempfile.TemporaryDirectory() as yamnet_extract_dir:
#     with tarfile.open(yamnet_tflite_location, "r:gz") as tar:
#         tar.extractall(path=yamnet_extract_dir)
# 
#     yamnet_tflite = tflite.Interpreter(
#         model_path=str(Path(yamnet_extract_dir).joinpath("1.tflite")),
#         num_threads=4
#     )
# 
# input_details = yamnet_tflite.get_input_details()
# waveform_input_idx = input_details[0]["index"]
# output_details = yamnet_tflite.get_output_details()
# scores_output_idx = output_details[0]["index"]
# embeddings_output_idx = output_details[1]["index"]
# spectrogram_output_idx = output_details[2]["index"]
    
# Find the name of the class with the top score when mean-aggregated across frames.
def class_names_from_csv(class_map_csv_text):
    """Returns list of class names corresponding to score vector."""
    class_names = []
    with tf.io.gfile.GFile(class_map_csv_text) as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            class_names.append(row['display_name'])

    return class_names

LOCAL_YAMNET = "yamnet_v1.tar.gz"
local_yamnet_file = Path(__file__).parent.parent.joinpath("local_weights", "yamnet", LOCAL_YAMNET)
# yamnet = hub.load('https://tfhub.dev/google/yamnet/1')
yamnet = hub.load('https://www.kaggle.com/models/google/yamnet/TensorFlow2/yamnet/1')
yamnet_custom = YAMNetArchitecture(local_yamnet_file).Model

official_weights = {w.name.split(":")[0] : w.numpy() for w in yamnet._yamnet.variables}

tensors_equal = 0
shapes_match = 0
for layer in yamnet_custom.layers:
    name = layer.name
    if '_depthwise_conv_bn' in name:
        tf_prefix = name.replace('_depthwise_conv_bn', '/depthwise_conv/bn')
    elif '_pointwise_conv_bn' in name:
        tf_prefix = name.replace('_pointwise_conv_bn', '/pointwise_conv/bn')
    elif '_conv_bn' in name:
        tf_prefix = name.replace('_conv_bn', '/conv/bn')
    elif '_' in name:
        tf_prefix = name.replace('_', '/', 1)
    else:
        tf_prefix = name

    # 1. Assign Conv2D / DepthwiseConv2D Kernels
    if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
        for var_suffix in ['/kernel', '/depthwise_kernel']:
            key = tf_prefix + var_suffix
            if key in official_weights:
                all_equal = np.equal(layer.weights[0], official_weights[key]).all()
                same_shape = layer.weights[0].shape == official_weights[key].shape
                if all_equal:
                    tensors_equal += 1
                if same_shape:
                    shapes_match += 1
                break

    # 2. Assign BatchNormalization Tensors (beta, moving_mean, moving_variance)
    elif isinstance(layer, tf.keras.layers.BatchNormalization):
        if f"{tf_prefix}/beta" in official_weights:
            all_equal = np.equal(layer.beta, official_weights[f"{tf_prefix}/beta"]).all()
            same_shape = layer.beta.shape == official_weights[f"{tf_prefix}/beta"].shape
            if all_equal:
                tensors_equal += 1
            if same_shape:
                shapes_match += 1

        if f"{tf_prefix}/moving_mean" in official_weights:
            all_equal = np.equal(layer.moving_mean, official_weights[f"{tf_prefix}/moving_mean"]).all()
            same_shape = layer.moving_mean.shape == official_weights[f"{tf_prefix}/moving_mean"].shape
            if all_equal:
                tensors_equal += 1
            if same_shape:
                shapes_match += 1

        if f"{tf_prefix}/moving_variance" in official_weights:
            all_equal = np.equal(layer.moving_variance, official_weights[f"{tf_prefix}/moving_variance"]).all()
            same_shape = layer.moving_variance.shape  == official_weights[f"{tf_prefix}/moving_variance"].shape
            if all_equal:
                tensors_equal += 1
            if same_shape:
                shapes_match += 1

class_map_path = yamnet.class_map_path().numpy()
class_names = class_names_from_csv(class_map_path)

audio_file = Path(__file__).parent.parent.joinpath("training_data", "023d93ac-cbe0-47aa-a91c-06b3d8889e2c", "audio_16khz.wav")
audio_binary = tf.io.read_file(str(audio_file))
audio, audio_sample_rate = tf.audio.decode_wav(audio_binary)
audio = tf.reduce_mean(audio, axis=1)
scores, embeddings, spectrogram = yamnet(audio[:84480])

Params.tflite_compatible = True
waveform_padded = pad_waveform(audio[:15360], Params)
log_mel_spectrogram, features = waveform_to_log_mel_spectrogram_patches(waveform_padded, Params)

# yamnet_tflite.resize_tensor_input(waveform_input_idx, [len(waveform_padded)], strict=True)
# yamnet_tflite.allocate_tensors()
# yamnet_tflite.set_tensor(waveform_input_idx, waveform_padded)
# yamnet_tflite.invoke()
# tflite_spectrogram = yamnet_tflite.get_tensor(spectrogram_output_idx)
pdb.set_trace()

# Check intermediate layer outputs cleanly using functional Keras Model
relu_layers = [l.name for l in yamnet_custom.layers if 'relu' in l.name or 'pooling' in l.name]
for name in relu_layers:
    sub_model = tf.keras.Model(inputs=yamnet_custom.input, outputs=yamnet_custom.get_layer(name).output)
    
    # Run forward pass explicitly with training=False
    out = sub_model(features, training=False)
    
    sat_count = tf.reduce_sum(tf.cast(out == 6.0, tf.int32)).numpy()
    total = tf.size(out).numpy()
    pct = (sat_count / total) * 100
    print(f"{name:32s} | Min: {tf.reduce_min(out):6.2f} | Max: {tf.reduce_max(out):6.2f} | Saturated (==6.0): {sat_count:5d} ({pct:5.1f}%)")

pdb.set_trace()
scores_np = scores.numpy()

plt.figure(figsize=(10, 6))

# Plot the waveform.
plt.subplot(3, 1, 1)
plt.plot(audio)
plt.xlim([0, len(audio)])

# Plot the log-mel spectrogram (returned by the model).
plt.subplot(3, 1, 2)
plt.imshow(spectrogram.numpy().T, aspect='auto', interpolation='nearest', origin='lower')

# Plot and label the model output scores for the top-scoring classes.
mean_scores = np.mean(scores, axis=0)
top_n = 10
top_class_indices = np.argsort(mean_scores)[::-1][:top_n]
plt.subplot(3, 1, 3)
plt.imshow(scores_np[:, top_class_indices].T, aspect='auto', interpolation='nearest', cmap='gray_r')

# patch_padding = (PATCH_WINDOW_SECONDS / 2) / PATCH_HOP_SECONDS
# values from the model documentation
patch_padding = (0.025 / 2) / 0.01
plt.xlim([-patch_padding-0.5, scores.shape[0] + patch_padding-0.5])
# Label the top_N classes.
yticks = range(0, top_n, 1)
plt.yticks(yticks, [class_names[top_class_indices[x]] for x in yticks])
_ = plt.ylim(-0.5 + np.array([top_n, 0]))

plt.show()
