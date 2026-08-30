import os
os.environ["TF_ENABLE_LEGACY_CONVERTER"] = "1"

import sys
import tensorflow as tf
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from ad_detector_nn import AdDetectorNN
import pdb

def convert_to_tflite(
    weights_path="weights.h5",
    output_tflite_path="ad_detector_fp16.tflite",
    mobilenet_weights_path=None,
    yamnet_weights_path=None,
    sequence_length=10,
    video_frame_shape=(224, 224, 3),
    video_frames_per_audio=6,
    num_classes=3
):
    print("1. Instantiating AdDetectorNN model...")
    # Instantiate your custom Subclassed Keras model wrapper
    wrapper_model = AdDetectorNN(
        sequence_length=sequence_length,
        video_frame_shape=video_frame_shape,
        video_frames_per_audio=video_frames_per_audio,
        num_classes=num_classes,
        mobilenet_weights=mobilenet_weights_path,
        yamnet_weights=yamnet_weights_path
    )

    dummy_audio = tf.zeros((1, wrapper_model._SEQ_LEN, wrapper_model._params.patch_frames, wrapper_model._params.patch_bands))
    dummy_video = tf.zeros((1, wrapper_model._VIDEO_YAMNET_SEQUENCE, *wrapper_model._VIDEO_FRAME_SHAPE))
    _ = wrapper_model([dummy_audio, dummy_video])

    print(f"2. Loading weights from '{weights_path}'...")
    # Load weights directly onto the inner functional graph
    wrapper_model.load_weights(weights_path)

    print("3. Extracting inner Functional model for TFLite conversion...")
    inner_model = wrapper_model.NeuralNet

    print("4. Initializing TFLite Converter directly from functional Keras model...")
    converter = tf.lite.TFLiteConverter.from_keras_model(inner_model)

    # FP16 Quantization
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]
    converter._experimental_lower_tensor_list_ops = False

    print("6. Converting to FP16 TFLite...")
    tflite_fp16_model = converter.convert()

    print(f"7. Saving model to '{output_tflite_path}'...")
    with open(output_tflite_path, "wb") as f:
        f.write(tflite_fp16_model)

    print(f"Successfully created {output_tflite_path} ({Path(output_tflite_path).stat().st_size / (1024*1024):.2f} MB)")

if __name__ == "__main__":

    local_weights_dir = Path(__file__).parent.parent.joinpath("local_weights")
    convert_to_tflite(
        weights_path="S2A2_6.weights.h5",
        output_tflite_path="ad_detector_fp16.tflite",
        # Pass path strings if mobilenet/yamnet require initial weights, else leave None
        mobilenet_weights_path=local_weights_dir.joinpath("mobilenet", "mobilenet_v3_small.weights.h5"), 
        yamnet_weights_path=local_weights_dir.joinpath("yamnet", "yamnet_v1.tar.gz")  # adjust to your path
    )