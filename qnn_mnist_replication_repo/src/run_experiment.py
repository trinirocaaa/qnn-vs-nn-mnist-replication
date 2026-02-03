"""
CLI entrypoint.

Examples:
- Short run:
  python -m src.run_experiment --mode both --epochs 3 --num-examples 500

- Full run:
  python -m src.run_experiment --mode both --epochs 3
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf

from .data import load_dataset, circuits_from_images
from .qnn import build_qnn_model, circuits_to_tensor, bool_to_hinge
from .nn import build_fair_nn
from .metrics import save_history_csv, save_json, plot_curves


def _set_seed(seed: int) -> None:
    tf.random.set_seed(seed)
    np.random.seed(seed)


def train_qnn(x_train_bin, y_train_bool, x_test_bin, y_test_bool, epochs: int, batch_size: int, num_examples: int | None):
    model = build_qnn_model()

    x_train_use = x_train_bin[:num_examples] if num_examples else x_train_bin
    y_train_use = y_train_bool[:num_examples] if num_examples else y_train_bool

    # encode images -> circuits -> tfq tensors
    train_circuits = circuits_from_images(x_train_use)
    test_circuits = circuits_from_images(x_test_bin)

    x_train_t = circuits_to_tensor(train_circuits)
    x_test_t = circuits_to_tensor(test_circuits)

    y_train_h = bool_to_hinge(tf.constant(y_train_use))
    y_test_h = bool_to_hinge(tf.constant(y_test_bool))

    history = model.fit(
        x_train_t,
        y_train_h,
        batch_size=batch_size,
        epochs=epochs,
        verbose=1,
        validation_data=(x_test_t, y_test_h),
    )

    # Evaluate with hinge labels for metric consistency
    results = model.evaluate(x_test_t, y_test_h, verbose=0)
    return history, {"loss": float(results[0]), "hinge_accuracy": float(results[1])}


def train_nn(x_train_bin, y_train_bool, x_test_bin, y_test_bool, epochs: int, batch_size: int, num_examples: int | None):
    model = build_fair_nn()

    x_train_use = x_train_bin[:num_examples] if num_examples else x_train_bin
    y_train_use = y_train_bool[:num_examples] if num_examples else y_train_bool

    history = model.fit(
        x_train_use,
        y_train_use.astype(np.float32),
        batch_size=batch_size,
        epochs=epochs,
        verbose=1,
        validation_data=(x_test_bin, y_test_bool.astype(np.float32)),
    )
    results = model.evaluate(x_test_bin, y_test_bool.astype(np.float32), verbose=0)
    return history, {"loss": float(results[0]), "accuracy": float(results[1])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["qnn", "nn", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-examples", type=int, default=0, help="Use only first N training examples (0 = all).")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-remove-collisions", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="results")

    args = parser.parse_args()
    _set_seed(args.seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(threshold=args.threshold, remove_collisions=(not args.no_remove_collisions))

    num_examples = args.num_examples if args.num_examples and args.num_examples > 0 else None

    metrics = {
        "config": {
            "mode": args.mode,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "num_examples": num_examples,
            "threshold": args.threshold,
            "remove_collisions": (not args.no_remove_collisions),
            "seed": args.seed,
        }
    }

    if args.mode in ("qnn", "both"):
        h_qnn, m_qnn = train_qnn(
            ds.x_train_bin, ds.y_train_bool,
            ds.x_test_bin, ds.y_test_bool,
            epochs=args.epochs, batch_size=args.batch_size, num_examples=num_examples
        )
        save_history_csv(h_qnn, outdir / "history_qnn.csv")
        metrics["qnn"] = m_qnn

    if args.mode in ("nn", "both"):
        h_nn, m_nn = train_nn(
            ds.x_train_bin, ds.y_train_bool,
            ds.x_test_bin, ds.y_test_bool,
            epochs=args.epochs, batch_size=args.batch_size, num_examples=num_examples
        )
        save_history_csv(h_nn, outdir / "history_nn.csv")
        metrics["nn"] = m_nn

    save_json(metrics, outdir / "metrics.json")

    # Plot curves
    if args.mode in ("qnn", "both"):
        plot_curves(
            {
                "qnn_loss": h_qnn.history.get("loss", []),
                "qnn_val_loss": h_qnn.history.get("val_loss", []),
            },
            title="QNN Loss",
            xlabel="Epoch",
            ylabel="Loss",
            outpath=outdir / "qnn_loss.png",
        )
        plot_curves(
            {
                "qnn_hinge_acc": h_qnn.history.get("hinge_accuracy", []),
                "qnn_val_hinge_acc": h_qnn.history.get("val_hinge_accuracy", []),
            },
            title="QNN Hinge Accuracy",
            xlabel="Epoch",
            ylabel="Hinge accuracy",
            outpath=outdir / "qnn_hinge_accuracy.png",
        )

    if args.mode in ("nn", "both"):
        plot_curves(
            {
                "nn_loss": h_nn.history.get("loss", []),
                "nn_val_loss": h_nn.history.get("val_loss", []),
            },
            title="NN Loss",
            xlabel="Epoch",
            ylabel="Loss",
            outpath=outdir / "nn_loss.png",
        )
        plot_curves(
            {
                "nn_acc": h_nn.history.get("accuracy", []),
                "nn_val_acc": h_nn.history.get("val_accuracy", []),
            },
            title="NN Accuracy",
            xlabel="Epoch",
            ylabel="Accuracy",
            outpath=outdir / "nn_accuracy.png",
        )


    print("Done. Outputs written to:", outdir.resolve())


if __name__ == "__main__":
    main()
