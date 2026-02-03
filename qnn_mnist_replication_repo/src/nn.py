"""
Classical baselines.

We include a *small* baseline ("fair NN") that uses the same 4x4 input as the QNN
and has a similar parameter budget.
"""

from __future__ import annotations

import tensorflow as tf


def build_fair_nn() -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Flatten(input_shape=(4, 4, 1)),
            tf.keras.layers.Dense(2, activation="relu"),
            tf.keras.layers.Dense(1),  # logits
        ]
    )
    model.compile(
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        optimizer=tf.keras.optimizers.Adam(),
        metrics=["accuracy"],
    )
    return model
