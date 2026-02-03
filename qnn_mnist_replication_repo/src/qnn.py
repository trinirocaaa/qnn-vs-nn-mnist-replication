"""
Quantum model definition (TFQ + Cirq).

We build:
- data qubits: 4x4 grid (16)
- readout qubit: single qubit
- ansatz: XX and ZZ layers from each data qubit -> readout qubit
- readout observable: Z on readout

Training uses hinge loss (labels in {-1, +1}).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import cirq
import sympy
import tensorflow as tf
import tensorflow_quantum as tfq


@dataclass(frozen=True)
class QuantumSpec:
    data_qubits: list[cirq.Qid]
    readout: cirq.Qid
    circuit: cirq.Circuit
    observable: cirq.PauliSum


class CircuitLayerBuilder:
    def __init__(self, data_qubits: list[cirq.Qid], readout: cirq.Qid):
        self.data_qubits = data_qubits
        self.readout = readout

    def add_layer(self, circuit: cirq.Circuit, gate: Callable, prefix: str) -> None:
        for i, qubit in enumerate(self.data_qubits):
            symbol = sympy.Symbol(f"{prefix}-{i}")
            circuit.append(gate(qubit, self.readout) ** symbol)


def create_quantum_spec() -> QuantumSpec:
    data_qubits = list(cirq.GridQubit.rect(4, 4))
    readout = cirq.GridQubit(-1, -1)
    circuit = cirq.Circuit()

    # prepare readout
    circuit.append([cirq.X(readout), cirq.H(readout)])

    builder = CircuitLayerBuilder(data_qubits, readout)
    builder.add_layer(circuit, cirq.XX, "xx1")
    builder.add_layer(circuit, cirq.ZZ, "zz1")

    # finalize readout basis
    circuit.append(cirq.H(readout))

    observable = cirq.Z(readout)
    return QuantumSpec(data_qubits=data_qubits, readout=readout, circuit=circuit, observable=observable)


def hinge_accuracy(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Metric compatible with hinge labels in {-1,+1}."""
    y_true = tf.squeeze(y_true) > 0.0
    y_pred = tf.squeeze(y_pred) > 0.0
    return tf.reduce_mean(tf.cast(y_true == y_pred, tf.float32))


def build_qnn_model() -> tf.keras.Model:
    spec = create_quantum_spec()
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(), dtype=tf.string),
            tfq.layers.PQC(spec.circuit, spec.observable),
        ]
    )
    model.compile(
        loss=tf.keras.losses.Hinge(),
        optimizer=tf.keras.optimizers.Adam(),
        metrics=[hinge_accuracy],
    )
    return model


def bool_to_hinge(y_bool: tf.Tensor) -> tf.Tensor:
    """Convert {False,True} -> {-1,+1}."""
    y = tf.cast(y_bool, tf.float32)
    return 2.0 * y - 1.0


def circuits_to_tensor(circuits: list[cirq.Circuit]) -> tf.Tensor:
    return tfq.convert_to_tensor(circuits)
