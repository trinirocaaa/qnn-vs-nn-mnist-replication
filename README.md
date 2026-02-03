# QNN vs NN on Downsampled MNIST (3 vs 6)

This repo reproduces a simplified version of the QNN image-classification idea from Farhi et al. (2018) by encoding **4×4 binarized MNIST** images into **Cirq** circuits and training a **TensorFlow Quantum (TFQ)** model.
It then compares the QNN to a *fair* classical baseline trained on the **same 4×4 inputs**.

> Why this is a good project: it documents a real replication attempt and shows the tradeoffs honestly (where the classical baseline wins and why).

## Reference
- Farhi et al., *Classification with Quantum Neural Networks on Near Term Processors* (2018)

## What this repo does
- Loads MNIST, filters digits **3 vs 6**
- Downscales images **28×28 → 4×4**, binarizes them
- Builds a QNN using a parametrized circuit + readout qubit (TFQ `PQC`)
- Builds a small classical NN with a similar parameter budget ("fair NN")
- Trains and saves plots/metrics into `results/`

## Quickstart

### 1) Create environment
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Run experiments

**Short run (fast):**
```bash
python -m src.run_experiment --mode both --epochs 3 --num-examples 500 --outdir results
```

**Full run (slower):**
```bash
python -m src.run_experiment --mode both --epochs 3 --outdir results
```

Outputs:
- `results/metrics.json`
- `results/history_qnn.csv`, `results/history_nn.csv`
- `results/accuracy.png`, `results/loss.png`

## Notes / Limitations
- TFQ is sensitive to library versions (see `requirements.txt` pins).
- The 4×4 binarization is a *severe* information bottleneck; classical models still tend to win on MNIST.
- This code uses an **ideal simulator** (no hardware noise). Real devices add additional constraints.

## Repo structure
```
src/
  data.py          # dataset + preprocessing
  qnn.py           # circuit + TFQ model
  nn.py            # classical baseline
  metrics.py       # plotting + metric export
  run_experiment.py
results/           # generated outputs (gitignored)
```

## Suggested improvements (future work)
- Swap binary X-encoding for rotation encoding (e.g., Ry angles).
- Try different circuit ansätze and depth; add entanglers between data qubits.
- Add robustness tests: label noise, image noise, distribution shift.
