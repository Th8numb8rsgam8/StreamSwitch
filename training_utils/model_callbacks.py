import io
import os
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

import pdb

def create_checkpoint_callback(checkpoint_file_name):

    # CHECKPOINT_DIR = Path(os.environ["SM_MODEL_DIR"]).parent.joinpath("checkpoints")
    CHECKPOINT_DIR = Path(__file__).parent.parent.joinpath("checkpoints")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Define the file pattern template
    checkpoint_path = CHECKPOINT_DIR.joinpath(checkpoint_file_name)

    # Create the Keras callback
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path, 
        verbose=1, 
        save_weights_only=True,
        save_best_only=True,
        monitor='val_accuracy',
        mode='max',
        save_freq='epoch' # Saves every epoch
    )

    return checkpoint_callback

def create_lr_reduction_callback():

    return tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_accuracy',      # Monitor validation accuracy
        factor=0.8,                  # Reduce LR by 50% when triggered
        patience=2,                  # Wait 2 epochs without improvement before decaying
        verbose=1,                   # Log LR reduction in stdout
        mode='max',                  # We want to maximize val_accuracy
        min_delta=0.003,             # Minimum threshold change to qualify as an improvement
        min_lr=1e-5                  # Lower bound limit for learning rate
    )

def create_early_stopping_callback():

    return tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        mode='max',
        restore_best_weights=True,   # Restores model to highest val_accuracy epoch
        verbose=1
    )


class TensorboardConfusionMatrix:

    def __init__(self, model, val_ds):

        self._get_predictions_and_truth(model, val_ds)

    def create_confusion_matrix(self, epoch, writer):

        cm = confusion_matrix(self._y_true, self._y_pred)
        cm_normalized = confusion_matrix(self._y_true, self._y_pred, normalize='true')
        class_names = ["Content", "Ad", "Transition"]

        plt.clf()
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
        # log_dir = Path(os.environ["SM_OUTPUT_DIR"]).joinpath("tensorboard")
        # log_dir = Path(__file__).parent.parent.joinpath("tensorboard")
        # os.makedirs(log_dir, exist_ok=True)
        # file_writer = tf.summary.create_file_writer(str(log_dir))

        with writer.as_default(step=epoch+1):
            tf.summary.image("Validation/Confusion_Matrix", cm_image, step=epoch+1)

        # plt.close(fig)

        print(f"Confusion matrix image successfully written for epoch {epoch+1}")
    
    @property
    def misclassifications(self):
        return self._misclassifications

    def _get_predictions_and_truth(self, model, val_ds):

        print("Capturing static validation samples safely...")

        decode_bytes = np.vectorize(lambda x: x.decode('utf-8'))

        y_true_list = []
        y_pred_list = []
        y_pred_probabilities = []
        video_paths = []
        video_segments = []
        video_detail = []
        video_channel = []
        is_transition = []
        video_audio_lag = []

        # Consume the dataset exactly ONCE
        for features, labels, metadata in val_ds:
            video_channel.extend(metadata["video_channel"].numpy())
            video_detail.extend(metadata["video_detail"].numpy())
            video_paths.extend(metadata["video_path"].numpy())
            is_transition.extend(metadata["is_transition"].numpy())
            video_segments.extend(metadata["video_indices"].numpy())
            video_audio_lag.extend(metadata["video_audio_lag"].numpy())
            # y_true_list.extend(np.argmax(labels.numpy(), axis=1))
            y_true_list.extend(labels.numpy())
            y_prob = model.predict(features) 
            y_pred_probabilities.append(y_prob)
            y_pred = np.argmax(y_prob, axis=1)
            y_pred_list.append(y_pred)

        # Combine the chunks into fixed NumPy arrays
        vids = decode_bytes(video_paths)
        vid_detail = decode_bytes(video_detail)
        channels = decode_bytes(video_channel)
        self._y_true = np.array(y_true_list)
        self._y_pred = np.concatenate(y_pred_list)

        df = pd.DataFrame(
            {
                "Video Channel": channels,
                "Video Detail": vid_detail,
                "Video Paths": vids,
                "Video Segments": video_segments,
                "True Label": self._y_true,
                "Pred Label": self._y_pred,
                "Pred Prob": np.concatenate(y_pred_probabilities).tolist(),
                "Is Transition": is_transition,
                "Video Audio Lag": video_audio_lag
            }
        )

        # self._misclassifications = df[df["True Label"] != df["Pred Label"]].reset_index(drop=True)
        self._misclassifications = df.reset_index(drop=True)

    def _plot_to_image(self, figure):

        """Converts a matplotlib figure into a TensorFlow-friendly image tensor."""
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        plt.close(figure)
        buf.seek(0)
        image = tf.image.decode_png(buf.getvalue(), channels=4)
        image = tf.expand_dims(image, 0)  # Add batch dimension
        return image

class EpochMisclassificationLogger(tf.keras.callbacks.Callback):

    def __init__(self, log_dir, val_dataset, write_on_epoch):
        super().__init__()
        self.writer = tf.summary.create_file_writer(log_dir)
        self.log_dir = Path(log_dir)
        self.val_dataset = val_dataset
        self.write_on_epoch = write_on_epoch

    def on_epoch_end(self, epoch, logs=None):

        if (epoch+1) in self.write_on_epoch:
            confusion_matrix_generator = TensorboardConfusionMatrix(self.model, self.val_dataset)
            with self.writer.as_default():
                confusion_matrix_generator.create_confusion_matrix(epoch, self.writer)
                misclassifications = confusion_matrix_generator.misclassifications
                # tf.summary.text(
                #     "misclassifications",
                #     tf.constant(misclassifications.to_markdown(index=False)),
                #     step=epoch+1
                # )
                misclassifications.to_csv(
                    self.log_dir.joinpath(f"misclassifications_epoch_{epoch+1}.csv"), index=False
                )
                self.writer.flush()