import os

if "TF_ENABLE_LEGACY_CONVERTER" in os.environ:
    del os.environ["TF_ENABLE_LEGACY_CONVERTER"]

import sys
import tensorflow as tf
from tensorflow.keras import layers, Model
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from ad_detector_nn import AdDetectorNN
import pdb

# Helper to retrieve weights directly from the model's weight list
def get_weight_by_name(model, weight_name):
    for w in model.weights:
        if weight_name in w.name:
            return w
    raise ValueError(f"Weight '{weight_name}' not found in model.")

def decouple_ad_detector(trained_ad_detector_model):
    """
    Slices a trained AdDetectorNN model into three sub-models that share 
    the exact same weights and preserve all reshaping/pooling math.
    """
    # Grab references to internal sub-modules and dimensions
    seq_len = trained_ad_detector_model._SEQ_LEN
    frame_shape = trained_ad_detector_model._VIDEO_FRAME_SHAPE
    total_frames = trained_ad_detector_model._VIDEO_YAMNET_SEQUENCE  # 33
    # audio_shape = trained_ad_detector_model._SPECTRAL_FEATURES_SHAPE
    
    # Get internal layer instances
    td_mobilenet_layer = trained_ad_detector_model.NeuralNet.get_layer("time_distributed_mobile_net")
    mobilenet_backbone = td_mobilenet_layer.mobilenet # Inner MobileNetV3Small instance
    yamnet_model = trained_ad_detector_model.NeuralNet.get_layer("YAMNet_Native") # Inner YAMNet instance
    
    # =========================================================================
    # STAGE 1: Standalone Single-Frame MobileNet Extractor (~3.5 ms on Pi 5)
    # Input:  (1, 224, 224, 3)
    # Output: (1, 576)
    # =========================================================================
    single_frame_input = layers.Input(shape=frame_shape, dtype=tf.float32, name="single_frame_input")
    single_frame_features = mobilenet_backbone(single_frame_input)
    
    stage1_mobilenet = Model(
        inputs=single_frame_input, 
        outputs=single_frame_features, 
        name="stage1_mobilenet"
    )

    # =========================================================================
    # STAGE 2: Visual Aggregator & Intra-step Pooling (<0.5 ms)
    # Input:  (1, 33, 576) pre-extracted features
    # Output: (1, SEQ_LEN, 1152) visual context
    # =========================================================================
    precomputed_33_features = layers.Input(shape=(total_frames, 576), dtype=tf.float32, name="precomputed_33_features")
    
    # Re-apply the gather indices and pooling math from TimeDistributedMobileNet
    # 1. Gather overlapping step indices (10, 6) -> Shape: (1, 10, 6, 576)
    structured_features = layers.Lambda(
        lambda x: tf.gather(x, td_mobilenet_layer.gather_indices, axis=1),
        name="gather_step_indices"
    )(precomputed_33_features)
    
    # 2. Re-apply intra-step pooling from NeuralNet
    mean_pool_layer = trained_ad_detector_model.NeuralNet.get_layer("intra_step_pooling_mean")
    max_pool_layer = trained_ad_detector_model.NeuralNet.get_layer("intra_step_pooling_max")
    concat_pooling_layer = trained_ad_detector_model.NeuralNet.get_layer("intra_step_combined_pooling")
    
    mean_pool = mean_pool_layer(structured_features)
    max_pool = max_pool_layer(structured_features)
    visual_context = concat_pooling_layer([mean_pool, max_pool])
    
    stage2_visual_aggregator = Model(
        inputs=precomputed_33_features,
        outputs=visual_context,
        name="stage2_visual_aggregator"
    )

    # =========================================================================
    # STAGE 2b: Decoupled Single-Patch YAMNet Extractor (~3.5 ms)
    # Input:  (1, 96, 64) single log-mel spectrogram patch
    # Output: (1, 1024) single audio embedding
    # =========================================================================
    single_patch_input = layers.Input(shape=(96, 64), dtype=tf.float32, name="single_patch_input")
    
    # YAMNet native expects a 3D input (batch, 96, 64) -> outputs (batch, 1024)
    single_audio_embedding = yamnet_model(single_patch_input)
    
    stage2b_yamnet = Model(
        inputs=single_patch_input,
        outputs=single_audio_embedding,
        name="stage2b_yamnet"
    )

    # =========================================================================
    # STAGE 3: Multimodal Fusion & Transformer Classifier (~2 ms on Pi 5)
    # Inputs: visual_context (1, 10, 1152), audio_spectral_features (1, 10, 96, 64)
    # Output: class predictions (1, NUM_CLASSES)
    # =========================================================================
    in_visual_context = layers.Input(shape=(seq_len, 1152), dtype=tf.float32, name="visual_context_input")
    # in_audio_spectral = layers.Input(shape=audio_shape, dtype=tf.float32, name="audio_spectral_input")
    in_audio_embeddings = layers.Input(shape=(seq_len, 1024), dtype=tf.float32, name="audio_embeddings_input")

    # Grab remaining downstream layers by their explicit names in NeuralNet
    # yamnet_flat = trained_ad_detector_model.NeuralNet.get_layer("flatten_audio_batch_seq")(in_audio_spectral)
    
    # YAMNet execution
    # yamnet_model = trained_ad_detector_model.NeuralNet.get_layer("YAMNet_Native")
    # yamnet_embeds_flat = yamnet_model(yamnet_flat)
    
    # audio_embeddings = trained_ad_detector_model.NeuralNet.get_layer("unflatten_audio_embeddings")(yamnet_embeds_flat)
    
    # Projections & Modality Biases
    video_projected = trained_ad_detector_model.NeuralNet.get_layer("video_proj")(in_visual_context)
    audio_projected = trained_ad_detector_model.NeuralNet.get_layer("audio_proj")(in_audio_embeddings)

    # Fetch the actual variable weights created via self.add_weight
    video_bias_weight = get_weight_by_name(trained_ad_detector_model, "video_modality")
    audio_bias_weight = get_weight_by_name(trained_ad_detector_model, "audio_modality")

    # Pass the retrieved weight tensors to the Add layers
    video_projected = trained_ad_detector_model.NeuralNet.get_layer("add_video_modality_bias")([
        video_projected, video_bias_weight
    ])
    audio_projected = trained_ad_detector_model.NeuralNet.get_layer("add_audio_modality_bias")([
        audio_projected, audio_bias_weight
    ])
    
    fused_sequence = trained_ad_detector_model.NeuralNet.get_layer("video_audio_fusion")([audio_projected, video_projected])
    
    # Positional Encodings
    # Stage 3 Positional Encoding (Deterministic TFLite Export)
    positions = tf.range(start=0, limit=seq_len, delta=1)

    pos_layer = layers.Embedding(
        input_dim=seq_len, 
        output_dim=128, 
        embeddings_initializer=tf.keras.initializers.GlorotUniform(seed=42),
        name="stage3_pos_embedding"
    )

    pos_embeddings = pos_layer(positions)
    pos_embeddings = layers.Lambda(lambda p: tf.expand_dims(p, axis=0), name="expand_pos_dim")(pos_embeddings)

    # Add directly into fused sequence
    x = layers.Add(name="add_positional_encoding")([fused_sequence, pos_embeddings])

    # Transformer & Classification Head
    x = trained_ad_detector_model.NeuralNet.get_layer("transformer_block")(x)
    x = trained_ad_detector_model.NeuralNet.get_layer("causal_last_token_extraction")(x)
    x = trained_ad_detector_model.NeuralNet.get_layer("post_transformer_dense")(x)
    predictions = trained_ad_detector_model.NeuralNet.get_layer("output")(x)
    
    stage3_classifier = Model(
        inputs=[in_visual_context, in_audio_embeddings],
        outputs=predictions,
        name="stage3_classifier"
    )

    return stage1_mobilenet, stage2_visual_aggregator, stage2b_yamnet, stage3_classifier
    # return stage1_mobilenet, stage2_aggregator, stage3_classifier

def convert_and_save(model, filename):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        # tf.lite.OpsSet.SELECT_TF_OPS
    ]
    tflite_model = converter.convert()
    with open(filename, "wb") as f:
        f.write(tflite_model)
    print(f"Exported: {filename}")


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

    s1_model, s2_aggregator_model, s2_yamnet_model, s3_model = decouple_ad_detector(wrapper_model)
    # convert_and_save(s1_model, "stage1_mobilenet_fp16.tflite")
    # convert_and_save(s2_model, "stage2_aggregator_fp16.tflite")
    # convert_and_save(s3_model, "stage3_classifier_fp16.tflite")
    pdb.set_trace()
    convert_and_save(s1_model, "stage1_mobilenet_fp16.tflite")
    convert_and_save(s2_aggregator_model, "stage2_aggregator_fp16.tflite")
    convert_and_save(s2_yamnet_model, "stage2_yamnet_fp16.tflite")
    convert_and_save(s3_model, "stage3_classifier_fp16.tflite")

    # print("3. Extracting inner Functional model for TFLite conversion...")
    # inner_model = wrapper_model.NeuralNet

    # # mobilenet = inner_model.get_layer("time_distributed_mobile_net").mobilenet
    # yamnet = inner_model.get_layer("YAMNet_Native")

    # print("4. Initializing TFLite Converter directly from functional Keras model...")
    # converter = tf.lite.TFLiteConverter.from_keras_model(yamnet)

    # # FP16 Quantization
    # converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # converter.target_spec.supported_types = [tf.float16]
    # converter.target_spec.supported_ops = [
    #     tf.lite.OpsSet.TFLITE_BUILTINS,
    #     # tf.lite.OpsSet.SELECT_TF_OPS
    # ]
    
    # print("6. Converting to FP16 TFLite...")
    # tflite_fp16_model = converter.convert()

    # print(f"7. Saving model to '{output_tflite_path}'...")
    # with open(output_tflite_path, "wb") as f:
    #     f.write(tflite_fp16_model)

    # print(f"Successfully created {output_tflite_path} ({Path(output_tflite_path).stat().st_size / (1024*1024):.2f} MB)")

if __name__ == "__main__":

    local_weights_dir = Path(__file__).parent.parent.joinpath("local_weights")
    convert_to_tflite(
        weights_path="S2A2_6.weights.h5",
        output_tflite_path="yamnet.tflite",
        # output_tflite_path="ad_detector_fp16.tflite",
        # Pass path strings if mobilenet/yamnet require initial weights, else leave None
        mobilenet_weights_path=local_weights_dir.joinpath("mobilenet", "mobilenet_v3_small.weights.h5"), 
        yamnet_weights_path=local_weights_dir.joinpath("yamnet", "yamnet_v1.tar.gz")  # adjust to your path
    )
