import tensorflow as tf

class SparseCategoricalFocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.0, alpha=None, from_logits=False, name="sparse_categorical_focal_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.gamma = gamma
        self.alpha = alpha
        self.from_logits = from_logits

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        
        # 1. Convert logits to probabilities if necessary
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred, axis=-1)
            
        # Clip probabilities to prevent log(0) numerical instability
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        
        # 2. Extract probability of true class: p_t
        p_t = tf.gather(y_pred, y_true, batch_dims=1, axis=-1)
        
        # 3. Calculate focal weight: (1 - p_t)^gamma
        focal_weight = tf.pow(1.0 - p_t, self.gamma)
        
        # 4. Standard sparse cross entropy loss
        scce = tf.keras.losses.sparse_categorical_crossentropy(
            y_true, y_pred, from_logits=False
        )
        
        # 5. Apply weight scaling
        focal_loss = focal_weight * scce
        
        return tf.reduce_mean(focal_loss)

    def get_config(self):
        config = super().get_config()
        config.update({
            "gamma": self.gamma,
            "alpha": self.alpha,
            "from_logits": self.from_logits,
        })
        return config