# Robustness of Learned Decoders for Quantum Error Correction

CISC 5800 final project. Learned decoders (logistic regression, MLP, 3D CNN) vs. minimum-weight
perfect matching (PyMatching) on the rotated surface code under circuit-level noise (Stim),
plus noise-drift and adversarial-fault robustness tests and a noise-augmented-training defense.

**Report:** [`paper/main.pdf`](paper/main.pdf) is the IEEE conference-format final report. Its LaTeX
source is [`paper/main.tex`](paper/main.tex) with [`paper/refs.bib`](paper/refs.bib). To build it,
upload the `paper/` folder to Overleaf or run `tectonic paper/main.tex`.
**Summary of numbers:** [`RESULTS.md`](RESULTS.md).

### Headline results

- **Distance 3:** an MLP and a 3D CNN beat MWPM by 8-11% at every noise rate (3 seeds).
- **Distance 5:** MWPM wins. The best network makes 1.10-1.22x as many errors. Capacity sweeps,
  learning curves and converged-vs-capped training all point to training data as the bottleneck
  (about 10^7 samples projected).
- **Noise drift:** networks trained at low noise are up to 36% worse at higher noise. MWPM stays
  within 7%. Training on a mixture of noise rates fixes this.
- **Physical-fault attacks:** one worst-case physical fault breaks the d=5 networks on 60-62% of
  inputs, against 44% for MWPM. Noise augmentation does not help.

## Setup

```bash
python -m venv --system-site-packages .venv      # reuses an existing torch install
.venv/Scripts/python -m pip install -r requirements.txt   # Windows; .venv/bin/python on Linux/Mac
```

## Run

```bash
.venv/Scripts/python run.py --config configs/final.json                # main run: d=3 + d=5 p=0.003 (~2-2.5 h on an RTX 3060)
.venv/Scripts/python run.py --config configs/final_d5.json             # rest of d=5 (CNN tuning, p=0.005/0.008, aug, seeds, attacks)
.venv/Scripts/python run.py --config configs/small.json                # development run (capacity sweep, learning curve)
.venv/Scripts/python run.py --config configs/mini_test.json            # 2-minute smoke test of every stage
.venv/Scripts/python run.py --config configs/mini.json --stages plots   # just redraw figures
.venv/Scripts/python run.py --config configs/mini.json --stages train --force  # retrain
```

Stages: `data`, `tune`, `train`, `eval`, `attack`, `plots`, `datasize`, `seeds`, `capacity`
(a config's `stage_order` sets the order; `configs/final.json` puts the headline results first). Datasets and trained
models are cached, so re-running a stage only recomputes what's missing. To scale up, copy
`configs/mini.json` to a new name (e.g. `configs/small.json`), change the numbers, and run it;
outputs go to `data/<name>/` and `results/<name>/` so configs never overwrite each other.

## Layout

| Path | What |
|---|---|
| `qecml/data.py` | Stim circuits, sampling, detector→3D-grid mapping, noise mixtures |
| `qecml/decoders.py` | MWPM, LogReg, Always-0, torch wrappers (common `predict(X)`) |
| `qecml/models.py` | MLP and 3D CNN |
| `qecml/train.py` | Adam + BCE training, early stopping on validation loss |
| `qecml/attacks.py` | Physical-fault attacks: random, white-box greedy, MWPM exhaustive k=1 |
| `qecml/experiments.py` | The pipeline stages |
| `qecml/plots.py` | Figures |
| `results/<name>/metrics/*.json` | Raw numbers behind every figure |
| `results/<name>/figures/*.png` | Figures |
| `results/<name>/log.txt` | Run log |

## Experiments

- **Data.** `surface_code:rotated_memory_z`, `rounds = d`, uniform depolarizing noise `p` on
  Cliffords, data idling, resets and measurements. Input = detection events; label = whether the
  logical observable flipped. Separate seeds per (d, p, split).
- **Decoders.** MWPM uses the circuit's own error model (it "knows" the noise). LogReg/MLP/CNN are
  trained per (d, p). `Always-0` shows the class prior (handles the class-imbalance question:
  a decoder must beat this to be useful). Loss is unweighted BCE by default (`pos_weight=1`)
  because a calibrated model minimises logical error rate at threshold 0.5.
- **Training protocol.** Adam + BCE, batch 1024. Learning rate is halved when validation loss
  stalls for 1 epoch (ReduceLROnPlateau); training stops when validation loss hasn't improved for
  4 epochs (early stopping), keeping the best weights. The log marks any run that hit the epoch
  cap instead (`HIT CAP`) and each checkpoint records `converged`.
- **Hyperparameter tuning.** Grid over learning rate {3e-4, 1e-3, 3e-3} x dropout {0, 0.1, 0.2},
  selected on validation loss at p=0.005 (MLP d=3 on 1M samples, MLP d=5 on a 1M subset, CNN d=3
  on 1M; the d=5 CNN on a 2x2 subgrid with 500k samples, via `configs/final_d5.json`). All later
  models use the chosen values. The test set is never used for any choice.
- **Seeds.** d=3 models retrained with 3 seeds at every noise rate, and d=5 at p=0.005, to measure
  run-to-run spread.
- **Data scaling.** d=5 test error vs. training-set size (50k-2M). The current code gives each size
  the same budget of gradient updates, so smaller sets get proportionally more epochs. The
  `small` run reported in the paper used a fixed 15-epoch cap.
- **Capacity.** MLP width sweep at one p: train vs. validation vs. test error.
- **Noise drift.** Every decoder trained at each p is tested at every p. For MWPM, "trained at" =
  the noise rate its edge weights were computed for.
- **Defense.** Noise-augmented models (`aug`) are trained on an equal mixture of all noise rates,
  same total training size.
- **Adversarial faults.** Each attack step inserts one *physical* fault taken from Stim's detector
  error model: `X' = X xor D[e]`, `y' = y xor L[e]`. Attacked syndromes are always physically
  realisable and the true label is updated accordingly. Budget `k` = faults inserted.
  - `random`: k random faults (same ones for every decoder).
  - `whitebox` (neural): greedy, each step picks the fault maximising the model's loss.
  - `transfer:<model>`: the inputs crafted against a neural model, fed to MWPM.
  - `whitebox` (MWPM): exhaustive search over all single faults (k=1).
