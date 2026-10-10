import tempfile
import tarfile
from pathlib import Path
import tensorflow as tf
import tensorflow_hub as hub
from tensorflow.keras import layers, Model, utils, applications
from utils import YAMNetArchitecture
from yamnet_official import Params

import pdb

@tf.keras.utils.register_keras_serializable(package="Custom")
class AdDetectorNN(Model):

    def __init__(
        self, 
        sequence_length, 
        video_frame_shape, 
        video_frames_per_audio, 
        num_classes,
        mobilenet_weights=None,
        yamnet_weights=None,
        **kwargs):

        super(AdDetectorNN, self).__init__(**kwargs)

        # self._max_log_samples = 10
        # self._train_misclassified_raw = []
        # self._val_misclassified_raw = []
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.acc_tracker = tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")
        # self.acc_tracker = tf.keras.metrics.CategoricalAccuracy(name='accuracy')
        # self.kl_tracker = tf.keras.metrics.KLDivergence(name='kl_divergence')

        # self.videoNN = self._video_neural_net_architecture(sequence_length, video_frame_shape)
        # self.audioNN = self._audio_neural_net_architecture(audio_frame_shape)
        # self.final_layer = layers.Dense(units=num_classes, activation='softmax', name='final_layer', dtype='float32')
        self._params = Params()

        self._SEQ_LEN = sequence_length
        self._FRAMES_PER_STEP = video_frames_per_audio
        self._VIDEO_YAMNET_SEQUENCE = int((sequence_length - 1) * video_frames_per_audio / 2  + video_frames_per_audio)
        self._VIDEO_FRAME_SHAPE = video_frame_shape
        self._NUM_CLASSES = num_classes
        self._VIDEO_INPUT_SHAPE = (self._VIDEO_YAMNET_SEQUENCE, *self._VIDEO_FRAME_SHAPE)
        # self._AUDIO_INPUT_SHAPE = (7680 * (self._SEQ_LEN + 1),)
        self._SPECTRAL_FEATURES_SHAPE = (self._SEQ_LEN, self._params.patch_frames, self._params.patch_bands)

        self._mobilenet_location = Path(mobilenet_weights) if mobilenet_weights else None
        self._yamnet_location = Path(yamnet_weights) if yamnet_weights else None
        self.NeuralNet = self._edge_device_ad_detector()

        # self.videoNN = self._video_neural_net_architecture(sequence_length, video_frame_shape)
        # self.audioNN = self._audio_neural_net_architecture(audio_frame_shape)
        # self.final_layer = layers.Dense(units=num_classes, activation='softmax', name='final_layer')

    def _edge_device_ad_detector(self):

        video_input = tf.keras.Input(shape=self._VIDEO_INPUT_SHAPE, dtype=tf.float32, name="video_frame_sequence")
        # audio_input = tf.keras.Input(shape=self._AUDIO_INPUT_SHAPE, dtype=tf.float32, name="raw_audio")
        audio_input = tf.keras.Input(shape=self._SPECTRAL_FEATURES_SHAPE, dtype=tf.float32, name="audio_spectral_features")

        mobilenet = TimeDistributedMobileNet(
            mobilenet_location=self._mobilenet_location, 
            video_frame_shape=self._VIDEO_FRAME_SHAPE,
            sequence_length=self._SEQ_LEN,
            frames_per_step=self._FRAMES_PER_STEP,
            hop_frames=self._FRAMES_PER_STEP / 2)(video_input)

        # shapes (batch_size, SEQUENCE_LENGTH, 576)
        mean_pool = tf.keras.layers.Lambda(lambda x: tf.reduce_mean(x, axis=2), name="intra_step_pooling_mean")(mobilenet)
        max_pool = tf.keras.layers.Lambda(lambda x: tf.reduce_max(x, axis=2), name="intra_step_pooling_max")(mobilenet)

        # Combined shape: (batch_size, SEQUENCE_LENGTH, 1152)
        visual_context = layers.Concatenate(axis=-1, name="intra_step_combined_pooling")([mean_pool, max_pool])

        # yamnet = hub.KerasLayer(self._yamnet_location, trainable=False, name="yamnet_layer")
        # yamnet = YamnetEmbeddingExtractor(self._yamnet_location, name="yamnet_layer")
        yamnet = YAMNetArchitecture(self._yamnet_location).Model
        yamnet.trainable = False

        # 1. Flatten (batch_size, SEQ_LEN, patch_frames, patch_bands) -> (batch_size * SEQ_LEN, patch_frames, patch_bands)
        flat_audio_input = layers.Lambda(
            lambda x: tf.reshape(x, [-1, self._params.patch_frames, self._params.patch_bands]),
            name="flatten_audio_batch_seq"
        )(audio_input)

        # 2. Pass 3D tensor into native YAMNet graph
        # Output shape: (batch_size * SEQ_LEN, 1024)
        flat_audio_embeddings = yamnet(flat_audio_input)

        # 3. Unflatten back to (batch_size, SEQ_LEN, 1024) using Lambda with dynamic reshaping
        audio_embeddings = layers.Lambda(
            lambda x: tf.reshape(x, [-1, self._SEQ_LEN, 1024]),
            name="unflatten_audio_embeddings"
        )(flat_audio_embeddings)

        # fused_sequence = layers.Concatenate(axis=-1, name="video_audio_fusion")([audio_embeddings, visual_context])

        # 4. Project into a uniform Transformer space (e.g., 128 dimensions)
        transformer_dim = 128
        modality_dim = transformer_dim // 2
        # x = layers.Dense(transformer_dim, activation="relu", name="transformer_projection")(fused_sequence)

        video_modality_bias = self.add_weight(shape=(1, 1, modality_dim), initializer="zeros", trainable=True, name="video_modality")
        audio_modality_bias = self.add_weight(shape=(1, 1, modality_dim), initializer="zeros", trainable=True, name="audio_modality")

        # Project each modality independently to the transformer space BEFORE joining
        video_projected = layers.Dense(modality_dim, activation=None, name="video_proj")(visual_context)
        audio_projected = layers.Dense(modality_dim, activation=None, name="audio_proj")(audio_embeddings)

        # Add Modality Token Bias (Learned or Static) to help attention heads separate signals
        # Add Modality Token Bias using explicit Keras Add layers
        video_projected = layers.Add(name="add_video_modality_bias")([video_projected, video_modality_bias])
        audio_projected = layers.Add(name="add_audio_modality_bias")([audio_projected, audio_modality_bias])

        # Fuse them in the aligned space
        # fused_sequence = layers.Add(name="video_audio_fusion")([audio_projected, video_projected])
        fused_sequence = layers.Concatenate(axis=-1, name="video_audio_fusion")([audio_projected, video_projected])

        # 5. Add Static Positional Encodings (TFLite converter friendly)
        positions = tf.range(start=0, limit=self._SEQ_LEN, delta=1)
        position_embeddings = layers.Embedding(input_dim=self._SEQ_LEN, output_dim=transformer_dim, name="position_embedding")(positions)
        # Explicitly add the batch dimension to make it 3D: shape (1, SEQ_LEN, 128)
        position_embeddings = layers.Lambda(lambda p: tf.expand_dims(p, axis=0), name="expand_pos_dim")(position_embeddings)
        x = layers.Add(name="add_positional_encoding")([fused_sequence, position_embeddings])

        # 6. Apply the Lightweight Transformer Block (Replaces the GRU)
        # Using 4 heads and keeping internal dims matched at 128
        x = LightweightTransformerEncoder(embedding_dim=transformer_dim, num_heads=4, ff_dim=128, name="transformer_block")(x)
        
        # 7. Aggregate temporal dimensions & Classify
        # Instead of return_sequences=False, we pool across the time dimension
        # x = layers.GlobalAveragePooling1D(name="temporal_pooling")(x)
        x = layers.Lambda(lambda t: t[:, -1, :], name="causal_last_token_extraction")(x)

        # x = layers.GRU(units=128, return_sequences=False, name="trainable_gru")(fused_sequence)

        x = layers.Dense(48, activation='relu', name="post_transformer_dense")(x)
        predictions = tf.keras.layers.Dense(units=self._NUM_CLASSES, activation='softmax', dtype=tf.float32, name="output")(x)
 
        model = tf.keras.Model(inputs=[audio_input, video_input], outputs=predictions)

        return model

    # def _video_neural_net_architecture(self, sequence_length, video_frame_shape):

    #     alexnet = self._alexnet_cnn(video_frame_shape)
    #     sequence_input = layers.Input(shape=(sequence_length, *video_frame_shape), name='video_input')
    #     time_distributed = layers.TimeDistributed(alexnet, name="Time_Distributed_AlexNet")(sequence_input)
    #     sequence_output = layers.LSTM(units=64, return_sequences=False)(time_distributed)
    #     model = Model(inputs=sequence_input, outputs=sequence_output, name="Video_Sequence_Model")

    #     # utils.plot_model(
    #     #     model,
    #     #     show_shapes=True,
    #     #     show_layer_names=True,
    #     #     expand_nested=True
    #     # )

    #     return model
    
    # def _alexnet_cnn(self, video_frame_shape):

    #     image_input = layers.Input(shape=video_frame_shape, name='image_input')

    #     # 1st Convolutional Layer
    #     x = layers.Conv2D(filters=96, kernel_size=(11, 11), strides=(4, 4), padding='valid', name="video_conv_1")(image_input)
    #     x = layers.BatchNormalization()(x)
    #     x = layers.Activation('relu')(x)
    #     x = layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2), padding='valid', name="video_pool_1")(x)

    #     # 2nd Convolutional Layer
    #     x = layers.Conv2D(filters=256, kernel_size=(5, 5), strides=(1, 1), padding='same',name="video_conv_2")(x)
    #     x = layers.BatchNormalization()(x)
    #     x = layers.Activation('relu')(x)
    #     x = layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2), padding='valid', name="video_pool_2")(x)

    #     # 3rd Convolutional Layer
    #     x = layers.Conv2D(filters=384, kernel_size=(3, 3), strides=(1, 1), padding='same', name="video_conv_3")(x)
    #     x = layers.BatchNormalization()(x)
    #     x = layers.Activation('relu')(x)

    #     # 4th Convolutional Layer
    #     x = layers.Conv2D(filters=384, kernel_size=(3, 3), strides=(1, 1), padding='same', name="video_conv_4")(x)
    #     x = layers.BatchNormalization()(x)
    #     x = layers.Activation('relu')(x)

    #     # 5th Convolutional Layer
    #     x = layers.Conv2D(filters=256, kernel_size=(3, 3), strides=(1, 1), padding='same', name="video_conv_5")(x)
    #     x = layers.BatchNormalization()(x)
    #     x = layers.Activation('relu')(x)
    #     x = layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2), padding='valid', name="video_pool_3")(x)

    #     # Flatten for fully connected layers
    #     x = layers.Flatten()(x)

    #     # 1st Fully Connected Layer
    #     x = layers.Dense(units=4096, activation='relu', name="video_dense_1")(x)
    #     x = layers.Dropout(0.5, name="video_dropout_1")(x)

    #     # 2nd Fully Connected Layer
    #     x = layers.Dense(units=4096, activation='relu', name="video_dense_2")(x)
    #     outputs = layers.Dropout(0.5, name="video_dropout_2")(x)

    #     model = Model(inputs=image_input, outputs=outputs, name="alexnet_architecture_nn")

    #     return model
    
    # def _audio_neural_net_architecture(self, audio_frame_shape):

    #     audio_input = layers.Input(shape=audio_frame_shape, name='audio_input')

    #     x = layers.Conv2D(filters=24, kernel_size=(3, 3), strides=(1, 1), padding='valid', name="audio_conv_1")(audio_input)
    #     x = layers.BatchNormalization()(x)
    #     x = layers.Activation('relu')(x)
    #     x = layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2), padding='valid', name="audio_pool_1")(x)

    #     x = layers.Conv2D(filters=64, kernel_size=(5, 5), strides=(1, 1), padding='same', name="audio_conv_2")(x)
    #     x = layers.BatchNormalization()(x)
    #     x = layers.Activation('relu')(x)
    #     x = layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2), padding='valid', name="audio_pool_2")(x)

    #     x = layers.Conv2D(filters=96, kernel_size=(3, 3), strides=(1, 1), padding='same', name="audio_conv_3")(x)
    #     x = layers.BatchNormalization()(x)
    #     x = layers.Activation('relu')(x)

    #     x = layers.Conv2D(filters=96, kernel_size=(3, 3), strides=(1, 1), padding='same', name="audio_conv_4")(x)
    #     x = layers.BatchNormalization()(x)
    #     x = layers.Activation('relu')(x)

    #     x = layers.Conv2D(filters=64, kernel_size=(3, 3), strides=(1, 1), padding='same', name="audio_conv_5")(x)
    #     x = layers.BatchNormalization()(x)
    #     x = layers.Activation('relu')(x)

    #     x = layers.Flatten()(x)

    #     x = layers.Dense(units=1024, activation='relu', name="audio_dense_1")(x)
    #     x = layers.Dropout(0.5, name="audio_dropout_1")(x)

    #     x = layers.Dense(units=1024, activation='relu', name="audio_dense_2")(x)
    #     outputs = layers.Dropout(0.5, name="audio_dropout_2")(x)

    #     model = Model(inputs=audio_input, outputs=outputs, name="audio_architecture_nn")

    #     return model

    @property
    def metrics(self):

        return [self.loss_tracker, self.acc_tracker]

    def train_step(self, data):
        x, y, _ = data

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            loss = self.compute_loss(x=x, y=y, y_pred=y_pred)

        trainable_vars = self.trainable_variables
        gradients = tape.gradient(loss, trainable_vars)
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))

        self.loss_tracker.update_state(loss)
        self.acc_tracker.update_state(y, y_pred)
        # self.kl_tracker.update_state(y, y_pred)

        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y, _ = data

        y_pred = self(x, training=False)
        loss = self.compute_loss(x=x, y=y, y_pred=y_pred)

        self.loss_tracker.update_state(loss)
        self.acc_tracker.update_state(y, y_pred)
        # self.kl_tracker.update_state(y, y_pred)

        return {m.name: m.result() for m in self.metrics}

    def call(self, inputs, training=None):

        # video_input, audio_input = inputs
        # video_output = self.videoNN(video_input)
        # audio_output = self.audioNN(audio_input)
        # merged = layers.Concatenate()([video_output, audio_output])
        # output = self.final_layer(merged)

        output = self.NeuralNet(inputs, training=training)

        return output
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "sequence_length":  self._SEQ_LEN,
            "video_frame_shape": self._VIDEO_FRAME_SHAPE,
            "video_frames_per_audio": self._FRAMES_PER_STEP,
            "num_classes": self._NUM_CLASSES,
            "mobilenet_weights": str(self._mobilenet_location),
            "yamnet_weights": str(self._yamnet_location)
        })
        return config

    @classmethod 
    def from_config(cls, config):
        return cls(**config)

@tf.keras.utils.register_keras_serializable(package="Custom")
class TimeDistributedMobileNet(layers.Layer):
    
    def __init__(self, mobilenet_location, video_frame_shape, sequence_length, frames_per_step, hop_frames, **kwargs):

        # Passing dtype='float32' blocks the mixed_float16 policy from infecting MobileNet
        super(TimeDistributedMobileNet, self).__init__(dtype='float32', **kwargs)
        
        self.video_frame_shape = video_frame_shape
        self.sequence_length = sequence_length
        self.frames_per_step = frames_per_step
        self.total_frames = sequence_length * frames_per_step

        # Build 2D index matrix for gathering overlapping steps
        # Outer loop: sequence_length (10 steps)
        # Inner loop: frames_per_step (6 frames per step)
        # Resulting shape: (10, 6) containing indices [[0..5], [3..8], ..., [27..32]]
        step_starts = tf.cast(tf.range(0, sequence_length * hop_frames, hop_frames), tf.int32) # [0, 3, 6, ..., 27]
        offsets = tf.cast(tf.range(0, frames_per_step), tf.int32)# [0, 1, 2, 3, 4, 5]
        self.gather_indices = tf.cast(step_starts[:, None] + offsets[None, :], tf.int32)       # Shape: (10, 6)

        self.mobilenet = applications.MobileNetV3Small(
            input_shape=self.video_frame_shape, 
            include_top=False, 
            pooling='avg', 
            weights=None,
            include_preprocessing=True
        )

        if mobilenet_location and mobilenet_location.exists(): 
            self.mobilenet.load_weights(mobilenet_location)
        else:
            print("No external weight file was loaded for mobilenet layers.")
        self.mobilenet.trainable = False

    def call(self, video_inputs, training=None):

        # # Expected input shape: (Batch_Size, TimeSteps, 224, 224, 3)
        # input_shape = tf.shape(video_inputs)
        # batch_size = input_shape[0]
        # timesteps = input_shape[1]
        
        # # Collapse Batch and Time dimensions to mimic TimeDistributed manually
        # # Reshaped shape: (Batch_Size * TimeSteps, 224, 224, 3)
        # flattened_frames = tf.reshape(video_inputs, [-1, *self.video_frame_shape])
        # flattened_frames = tf.cast(flattened_frames, tf.float32)
        
        # # Process frames purely in safe float32 space
        # features = self.mobilenet(flattened_frames, training=False) # Shape: (Batch_Size * TimeSteps, 576)
        
        # # Re-inflate the Time axis for your sequential GRU layer
        # # Restored shape: (Batch_Size, TimeSteps, 576)
        # video_sequence = tf.reshape(features, [batch_size, timesteps, 576])

        # return video_sequence

        # 1. Cast and collapse batch & frame axes to (Batch_Size * total_frames, 224, 224, 3)
        batch_size = tf.shape(video_inputs)[0]
        x = tf.cast(video_inputs, tf.float32)
        flattened_frames = tf.reshape(x, [-1, *self.video_frame_shape])
        
        # 2. Extract 576-dim feature vectors per frame
        features = self.mobilenet(flattened_frames, training=False) # Shape: (Batch_Size * total_frames, 576)

        # 3. Unflatten back to unique per-video frame representations
        # Shape: (Batch_Size, 33, 576)
        unique_frame_features = tf.reshape(features, [batch_size, -1, 576])
        
        # 4. Gather overlapping steps along axis=1
        # Shape: (Batch_Size, 10, 6, 576)
        structured_video_features = tf.gather(unique_frame_features, self.gather_indices, axis=1)

        return structured_video_features

@tf.keras.utils.register_keras_serializable(package="Custom")
class YamnetEmbeddingExtractor(layers.Layer):

    def __init__(self, yamnet_location, name=None, **kwargs):
        
        super(YamnetEmbeddingExtractor, self).__init__(name=name, dtype='float32', trainable=True, **kwargs)

        with tempfile.TemporaryDirectory() as yamnet_extract_dir:
            with tarfile.open(yamnet_location, "r:gz") as tar:
                tar.extractall(path=yamnet_extract_dir)
            self.yamnet = hub.KerasLayer(yamnet_extract_dir, trainable=True, name=name)

        # self._tempdir_handle = tempfile.TemporaryDirectory()
        # yamnet_extract_dir = self._tempdir_handle.name
        # with tarfile.open(yamnet_location, "r:gz") as tar:
        #     tar.extractall(path=yamnet_extract_dir)
        # self.yamnet = layers.TFSMLayer(
        #     yamnet_extract_dir, 
        #     trainable=False,
        #     call_endpoint='serving_default', 
        #     name=name)

    def call(self, inputs, training=None):

        def extract_single_waveform(waveform):

            waveform = tf.cast(waveform, tf.float32)
            # _, embeddings, _ = self.yamnet(waveform)
            outputs = self.yamnet(waveform)
            return outputs["output_1"]

        return tf.map_fn(
            fn=extract_single_waveform,
            elems=inputs,
            fn_output_signature=tf.float32
        )

    def compute_output_shape(self, input_shape):

        return (input_shape[0], None, 1024)
    
    def __del__(self):
        if hasattr(self, '_tempdir_handle'):
            self._tempdir_handle.cleanup()


@tf.keras.utils.register_keras_serializable(package="Custom")
class LightweightTransformerEncoder(layers.Layer):

    def __init__(self, embedding_dim=128, num_heads=4, ff_dim=128, rate=0.3, **kwargs):

        super().__init__(**kwargs)

        # key_dim is set relative to your embedding space dimensions
        self.mha = layers.MultiHeadAttention(
            num_heads=num_heads, 
            key_dim=embedding_dim // num_heads,
            dropout=rate)
        
        # Low-overhead Pointwise Feed-Forward Network
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),
            layers.Dense(embedding_dim)
        ])
        
        # LayerNorm runs efficiently via ARM vector instructions on the Pi
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=None):

        seq_len = tf.shape(inputs)[1]
        
        # Build causal mask matrix
        causal_mask = tf.linalg.band_part(
            tf.ones((seq_len, seq_len), dtype=tf.bool), -1, 0
        )

        # 1. Multi-Head Self-Attention + Residual
        norm_inputs = self.layernorm1(inputs)
        attn_output = self.mha(
            query=norm_inputs, 
            value=norm_inputs,
            key=norm_inputs,
            attention_mask=causal_mask,
            training=training
        )
        x = inputs + self.dropout1(attn_output, training=training)
        # attn_output = self.mha(inputs, inputs, training=training)
        # attn_output = self.dropout1(attn_output, training=training)
        # out1 = self.layernorm1(inputs + attn_output)
        
        # 2. Feed-Forward Network + Residual
        norm_x = self.layernorm2(x)
        ffn_output = self.ffn(norm_x, training=training)
        return x + self.dropout2(ffn_output, training=training)
        # ffn_output = self.ffn(out1, training=training)
        # ffn_output = self.dropout2(ffn_output, training=training)
        # return self.layernorm2(out1 + ffn_output)

################################################################################

# class AdDetectorNN(Model):
# 
#     def __init__(
#         self, 
#         sequence_length, 
#         video_frame_shape, 
#         video_frames_per_audio, 
#         num_classes,
#         mobilenet_weights,
#         yamnet_weights):
# 
#         super(AdDetectorNN, self).__init__()
# 
#         self._SEQ_LEN = sequence_length
#         self._FRAMES_PER_STEP = video_frames_per_audio
#         self._VIDEO_FRAME_SHAPE = video_frame_shape
#         self._NUM_CLASSES = num_classes
#         self._VIDEO_INPUT_SHAPE = (self._SEQ_LEN * self._FRAMES_PER_STEP, *self._VIDEO_FRAME_SHAPE)
#         self._AUDIO_INPUT_SHAPE = (7680 * (self._SEQ_LEN + 1),)
# 
#         self._mobilenet_location = mobilenet_weights
#         self._yamnet_location = yamnet_weights
#         self.NeuralNet = self._edge_device_ad_detector()
# 
#     def _edge_device_ad_detector(self):
# 
#         video_input = tf.keras.Input(shape=self._VIDEO_INPUT_SHAPE, dtype=tf.float32, name="video_frame_sequence")
#         audio_input = tf.keras.Input(shape=self._AUDIO_INPUT_SHAPE, dtype=tf.float32, name="raw_audio")
# 
#         # 1. Extract Visual Features
#         mobilenet = TimeDistributedMobileNet(self._mobilenet_location, self._VIDEO_FRAME_SHAPE)(video_input)
#         reshaped_video_features = layers.Reshape((self._SEQ_LEN, self._FRAMES_PER_STEP, 576), name="reshape_video_frames")(mobilenet)
#         visual_context = tf.keras.layers.Lambda(lambda x: tf.reduce_mean(x, axis=2), name="intra_step_pooling")(reshaped_video_features)
# 
#         # 2. Extract Audio Features
#         yamnet = YamnetEmbeddingExtractor(self._yamnet_location, name="yamnet_layer")
#         audio_embeddings = yamnet(audio_input)
# 
#         # 3. Multi-Modal Fusion
#         fused_sequence = layers.Concatenate(axis=-1, name="video_audio_fusion")([audio_embeddings, visual_context])
#         
#         # 4. Project into a uniform Transformer space (e.g., 128 dimensions)
#         transformer_dim = 128
#         x = layers.Dense(transformer_dim, activation="relu", name="transformer_projection")(fused_sequence)
#         
#         # 5. Add Static Positional Encodings (TFLite converter friendly)
#         positions = tf.range(start=0, limit=self._SEQ_LEN, delta=1)
#         position_embeddings = layers.Embedding(input_dim=self._SEQ_LEN, output_dim=transformer_dim, name="position_embedding")(positions)
#         x = x + position_embeddings
# 
#         # 6. Apply the Lightweight Transformer Block (Replaces the GRU)
#         # Using 4 heads and keeping internal dims matched at 128
#         x = LightweightTransformerEncoder(embedding_dim=transformer_dim, num_heads=4, ff_dim=128, name="transformer_block")(x)
#         
#         # 7. Aggregate temporal dimensions & Classify
#         # Instead of return_sequences=False, we pool across the time dimension
#         x = layers.GlobalAveragePooling1D(name="temporal_pooling")(x)
#         x = layers.Dense(48, activation='relu')(x)
#         predictions = tf.keras.layers.Dense(units=self._NUM_CLASSES, activation='softmax', dtype=tf.float32, name="output")(x)
#  
#         model = tf.keras.Model(inputs=[audio_input, video_input], outputs=predictions)
# 
#         return model