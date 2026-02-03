"""
Data loading + preprocessing for QNN/NN experiments.

Pipeline:
1) Load MNIST from tf.keras
2) Filter digits 3 and 6
3) Downscale 28x28 -> 4x4 (float in [0,1])
4) Optional: remove contradicting samples (collisions created by downscaling)
5) Binarize using threshold
6) For QNN: encode binary images into Cirq circuits (X on "on" pixels)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Optional

import collections
import numpy as np
import tensorflow as tf
import cirq


@dataclass(frozen=True)
class Dataset:
    x_train_small: np.ndarray        # float32, shape (N, 4, 4, 1), in [0,1]
    y_train_bool: np.ndarray         # bool, True for 3, False for 6
    x_test_small: np.ndarray
    y_test_bool: np.ndarray
    x_train_bin: np.ndarray          # float32 0/1
    x_test_bin: np.ndarray           # float32 0/1


def filter_36(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Keep only digits 3 and 6; map labels to bool (True for 3, False for 6)."""
    keep = (y == 3) | (y == 6)
    x, y = x[keep], y[keep]
    y = (y == 3)
    return x, y


def downscale_to_4x4(x: np.ndarray) -> np.ndarray:
    """Downscale (N, 28, 28, 1) -> (N, 4, 4, 1)."""
    return tf.image.resize(x, (4, 4)).numpy()


def remove_contradicting(xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove samples that collide after preprocessing (same flattened image but different labels).
    This can happen after aggressive downscaling/binarization.
    """
    mapping = collections.defaultdict(set)
    orig_x = {}
    for x, y in zip(xs, ys):
        key = tuple(x.flatten())
        orig_x[key] = x
        mapping[key].add(bool(y))

    new_x, new_y = [], []
    for key, labels in mapping.items():
        if len(labels) == 1:
            new_x.append(orig_x[key])
            new_y.append(next(iter(labels)))
        # else: drop contradicting collisions

    return np.array(new_x), np.array(new_y)


def binarize(x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert float images to 0/1 float32."""
    return np.array(x > threshold, dtype=np.float32)


def load_dataset(threshold: float = 0.5, remove_collisions: bool = True) -> Dataset:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # scale to [0,1] and add channel dim
    x_train = x_train[..., np.newaxis].astype(np.float32) / 255.0
    x_test = x_test[..., np.newaxis].astype(np.float32) / 255.0

    x_train, y_train = filter_36(x_train, y_train)
    x_test, y_test = filter_36(x_test, y_test)

    x_train_small = downscale_to_4x4(x_train)
    x_test_small = downscale_to_4x4(x_test)

    if remove_collisions:
        x_train_small, y_train = remove_contradicting(x_train_small, y_train)

    x_train_bin = binarize(x_train_small, threshold=threshold)
    x_test_bin = binarize(x_test_small, threshold=threshold)

    return Dataset(
        x_train_small=x_train_small,
        y_train_bool=y_train.astype(bool),
        x_test_small=x_test_small,
        y_test_bool=y_test.astype(bool),
        x_train_bin=x_train_bin,
        x_test_bin=x_test_bin,
    )


def image_to_circuit(image_4x4_bin: np.ndarray) -> cirq.Circuit:
    """Encode a 4x4 binary image into a Cirq circuit via X gates."""
    values = np.ndarray.flatten(image_4x4_bin)
    qubits = cirq.GridQubit.rect(4, 4)
    circuit = cirq.Circuit()
    for i, value in enumerate(values):
        if value:
            circuit.append(cirq.X(qubits[i]))
    return circuit


def circuits_from_images(x_bin: np.ndarray) -> list[cirq.Circuit]:
    """Convert (N,4,4,1) binary images to Cirq circuits."""
    return [image_to_circuit(img) for img in x_bin]
