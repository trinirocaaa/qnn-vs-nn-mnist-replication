"""
Utilities for saving metrics + plotting.

Produces:
- metrics.json
- history_*.csv
- loss.png / accuracy.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import matplotlib.pyplot as plt


def save_history_csv(history, path: Path) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(history.history.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch"] + keys)
        for i in range(len(history.history[keys[0]])):
            row = [i] + [history.history[k][i] for k in keys]
            writer.writerow(row)


def save_json(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def plot_curves(curves: Dict[str, list[float]], title: str, xlabel: str, ylabel: str, outpath: Path) -> None:
    outpath.parent.mkdir(parents=True, exist_ok=True)
    for name, values in curves.items():
        plt.plot(values, label=name)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
