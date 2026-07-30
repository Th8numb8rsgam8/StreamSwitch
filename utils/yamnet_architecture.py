import tarfile
import tempfile
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

import pdb

class YAMNetArchitecture:

    def __init__(self, yamnet_location):

        self._YAMNET_URL = 'https://www.kaggle.com/models/google/yamnet/TensorFlow2/yamnet/1'
        self._model = self._build_yamnet()

        if yamnet_location and yamnet_location.exists():
            self._map_pretrained_weights(yamnet_location)
        else:
            print("No external YAMNet weights were loaded to these layers.")

    @property
    def Model(self):
        return self._model

    def _conv_block(self, x, filters, kernel_size, strides, block_id):
        """Standard Conv -> BN -> ReLU block."""
        x = layers.Conv2D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding='same',
            use_bias=False,
            activation=None,
            name=f'layer{block_id}_conv'
        )(x)
        x = layers.BatchNormalization(
            scale=False, # Disable gamma (match official YAMNet)
            center=True, # Keep beta
            epsilon=1e-4,
            name=f'layer{block_id}_conv_bn'
        )(x)
        return layers.ReLU(name=f'layer{block_id}_relu')(x)

    def _separable_conv_block(self, x, pointwise_filters, strides, block_id):
        """Depthwise Separable Conv block matching YAMNet specs."""
        # 1. Depthwise Layer
        x = layers.DepthwiseConv2D(
            kernel_size=(3, 3),
            strides=strides,
            depth_multiplier=1,
            padding='same',
            use_bias=False,
            activation=None,
            name=f'layer{block_id}_depthwise_conv'
        )(x)
        x = layers.BatchNormalization(
            scale=False,
            center=True,
            epsilon=1e-4,
            name=f'layer{block_id}_depthwise_conv_bn'
        )(x)
        x = layers.ReLU(name=f'layer{block_id}_depthwise_relu')(x)

        # 2. Pointwise Layer
        x = layers.Conv2D(
            filters=pointwise_filters,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding='same',
            use_bias=False,
            activation=None,
            name=f'layer{block_id}_pointwise_conv'
        )(x)
        x = layers.BatchNormalization(
            scale=False,
            center=True,
            epsilon=1e-4,
            name=f'layer{block_id}_pointwise_conv_bn'
        )(x)
        return layers.ReLU(name=f'layer{block_id}_pointwise_relu')(x)

    def _build_yamnet(self, num_classes=521, num_spectrogram_bins=64):
        """
        Constructs the exact native YAMNet graph.
        Input shape: (batch_size, num_frames, 64) -> spectrogram patches
        """
        # Spectrogram input format: [batch, frames, bins] -> expand dim to [batch, frames, bins, 1]
        spectrogram_input = layers.Input(shape=(None, num_spectrogram_bins), name='spectrogram_input')
        # x = layers.Reshape((-1, num_spectrogram_bins, 1), name='expand_channel')(spectrogram_input)
        x = layers.Lambda(lambda t: tf.expand_dims(t, axis=-1), name='expand_channel')(spectrogram_input)
        # Layer 1: Entry Conv
        x = self._conv_block(x, filters=32, kernel_size=(3, 3), strides=(2, 2), block_id=1)

        # Layers 2 - 14: MobileNetV1 Depthwise Separable Blocks
        # Format: (pointwise_filters, strides, layer_id)
        block_configs = [
            (64,   (1, 1), 2),
            (128,  (2, 2), 3),
            (128,  (1, 1), 4),
            (256,  (2, 2), 5),
            (256,  (1, 1), 6),
            (512,  (2, 2), 7),
            (512,  (1, 1), 8),
            (512,  (1, 1), 9),
            (512,  (1, 1), 10),
            (512,  (1, 1), 11),
            (512,  (1, 1), 12),
            (1024, (2, 2), 13),
            (1024, (1, 1), 14),
        ]

        for filters, strides, block_id in block_configs:
            x = self._separable_conv_block(x, pointwise_filters=filters, strides=strides, block_id=block_id)

        # Pooling and Embedding output (1024-dim)
        embeddings = layers.GlobalAveragePooling2D(name='global_average_pooling')(x)
        
        # Classification head (521 classes for AudioSet)
        # logits = layers.Dense(num_classes, activation=None, name='logits')(x)
        # predictions = layers.Activation('sigmoid', name='predictions')(logits)

        model = Model(inputs=spectrogram_input, outputs=embeddings, name='YAMNet_Native')

        return model

    def _map_pretrained_weights(self, yamnet_location):

        with tempfile.TemporaryDirectory() as yamnet_extract_dir:
            with tarfile.open(yamnet_location, "r:gz") as tar:
                tar.extractall(path=yamnet_extract_dir)

            raw_saved_model = tf.saved_model.load(yamnet_extract_dir)
            weight_dict = {}
            for v in raw_saved_model._yamnet.variables:
                clean_key = v.name.split(':')[0]  # Strip ':0' suffix
                weight_dict[clean_key] = v.numpy()
            
            tensors_assigned = 0
            for layer in self._model.layers:
                if len(layer.weights) == 0:
                    continue

                # Reconstruct SavedModel variable path prefix
                # e.g., 'layer1_conv'          -> 'yamnet/layer1/conv'
                # e.g., 'layer2_depthwise_bn'  -> 'yamnet/layer2/depthwise_conv/bn'
                # e.g., 'layer2_pointwise_bn'  -> 'yamnet/layer2/pointwise_conv/bn'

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

                # # 1. Assign Conv2D / DepthwiseConv2D Kernels
                # if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                #     for var_suffix in ['/kernel', '/depthwise_kernel']:
                #         key = tf_prefix + var_suffix
                #         if key in weight_dict:
                #             layer.weights[0].assign(weight_dict[key])
                #             tensors_assigned += 1
                #             break

                if isinstance(layer, tf.keras.layers.Conv2D):
                    key = tf_prefix + '/kernel'
                    if key in weight_dict:
                        layer.weights[0].assign(weight_dict[key])
                        tensors_assigned += 1

                # 4. Assign DepthwiseConv2D Kernels (WITH TRANSPOSE TWEAK)
                elif isinstance(layer, tf.keras.layers.DepthwiseConv2D):
                    key = tf_prefix + '/depthwise_kernel'
                    if key in weight_dict:
                        w = weight_dict[key]
                        # SavedModel depthwise format: (h, w, depth_multiplier, in_channels) -> (3, 3, 1, 1024)
                        # Keras DepthwiseConv2D format: (h, w, in_channels, depth_multiplier) -> (3, 3, 1024, 1)
                        if len(w.shape) == 4 and w.shape[2] == 1 and w.shape[3] > 1:
                            pdb.set_trace()
                            w = np.transpose(w, (0, 1, 3, 2))
                        
                        layer.weights[0].assign(w)
                        tensors_assigned += 1

                # 2. Assign BatchNormalization Tensors (beta, moving_mean, moving_variance)
                elif isinstance(layer, tf.keras.layers.BatchNormalization):
                    if f"{tf_prefix}/beta" in weight_dict:
                        layer.beta.assign(weight_dict[f"{tf_prefix}/beta"])
                        tensors_assigned += 1

                    if f"{tf_prefix}/moving_mean" in weight_dict:
                        layer.moving_mean.assign(weight_dict[f"{tf_prefix}/moving_mean"])
                        tensors_assigned += 1

                    if f"{tf_prefix}/moving_variance" in weight_dict:
                        layer.moving_variance.assign(weight_dict[f"{tf_prefix}/moving_variance"])
                        tensors_assigned += 1

        print(f"Pretrained YAMNet {tensors_assigned} weights successfully loaded into native model!")