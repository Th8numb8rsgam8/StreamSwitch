import io
import os
from pathlib import Path
import numpy as np
import tensorflow as tf
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

import pdb

def create_checkpoint_callback(checkpoint_file_name):

    CHECKPOINT_DIR = Path(os.environ["SM_MODEL_DIR"]).parent.joinpath("checkpoints")
    # CHECKPOINT_DIR = base_path.joinpath("checkpoints")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Define the file pattern template
    checkpoint_path = CHECKPOINT_DIR.joinpath(checkpoint_file_name)

    # Create the Keras callback
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path, 
        verbose=1, 
        save_weights_only=False,
        save_best_only=True,
        monitor='val_accuracy',
        mode='max',
        save_freq='epoch' # Saves every epoch
    )

    return checkpoint_callback

class TensorboardConfusionMatrix:

    def __init__(self, model, val_ds):

        self._get_predictions_and_truth(model, val_ds)

    def create_confusion_matrix(self):

        cm = confusion_matrix(self._y_true, self._y_pred)
        cm_normalized = confusion_matrix(self._y_true, self._y_pred, normalize='true')
        class_names = ["Content", "Ad", "Transition"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax1,
        )
        ax1.set_ylabel("Actual Class")
        ax1.set_xlabel("Predicted Class")
        ax1.set_title("Validation Confusion Matrix")

        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax2,
        )
        ax2.set_ylabel("Actual Class")
        ax2.set_xlabel("Predicted Class")
        ax2.set_title("Normalized Confusion Matrix")

        fig.suptitle("Validation Confusion Matrices", fontsize=14, fontweight='bold')
        fig.tight_layout()

        cm_image = self._plot_to_image(fig)

        # 5. Write it to the SageMaker TensorBoard directory
        log_dir = Path(os.environ["SM_OUTPUT_DIR"]).joinpath("tensorboard")
        # log_dir = "tensorboard"
        os.makedirs(log_dir, exist_ok=True)
        file_writer = tf.summary.create_file_writer(str(log_dir))

        with file_writer.as_default():
            tf.summary.image("Validation/Confusion_Matrix", cm_image, step=0)

        plt.close(fig)

        print(f"Confusion matrix image successfully written to {log_dir}")

    def _get_predictions_and_truth(self, model, val_ds):

        print("Capturing static validation samples safely...")

        val_features_batches = None
        y_true_list = []
        y_pred_list = []

        # Consume the dataset exactly ONCE
        for features, labels in val_ds:

            y_true_list.extend(labels.numpy())

            y_prob = model.predict(features) 

            y_pred = np.argmax(y_prob, axis=1)
            y_pred_list.append(y_pred)
            
            # # 2. Dynamically initialize the feature sub-lists on batch #0
            # if val_features_batches is None:
            #     num_feature_inputs = len(features) if isinstance(features, tuple) else 1
            #     val_features_batches = [[] for _ in range(num_feature_inputs)]
            
            # # 3. Extract each tensor from the features tuple
            # for idx in range(num_feature_inputs):
            #     val_features_batches[idx].append(features[idx].numpy())

        # Combine the chunks into fixed NumPy arrays
        # X_val_static = tuple(np.concatenate(batch_list, axis=0) for batch_list in val_features_batches)
        self._y_true = np.array(y_true_list)

        # y_prob = model.predict(X_val_static)
        # self._y_pred = np.argmax(y_prob, axis=1)
        self._y_pred = np.concatenate(y_pred_list)

    def _plot_to_image(self, figure):

        """Converts a matplotlib figure into a TensorFlow-friendly image tensor."""
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        plt.close(figure)
        buf.seek(0)
        image = tf.image.decode_png(buf.getvalue(), channels=4)
        image = tf.expand_dims(image, 0)  # Add batch dimension
        return image