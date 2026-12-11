# Results summary

Everything below is **measured** unless marked **PROJECTED**. The full write-up is the IEEE-format
paper in [`paper/main.pdf`](paper/main.pdf) (LaTeX source: [`paper/main.tex`](paper/main.tex)).

Two runs are used:

- `results/final/`: the main protocol. Hyperparameter grid search, a learning-rate schedule,
  training until early stopping, and 3 seeds. Covers d=3 and d=5 at all noise rates, plus the
  noise-drift and attack experiments. d=3 and the d=5, p=0.003 models come from
  `configs/final.json`. The rest of d=5 comes from `configs/final_d5.json`, which adds bf16 and a
  per-model wall-clock budget (270 s MLP, 390 s CNN). Four d=5 runs stopped on that budget: both
  `aug` models, one MLP seed, and the p=0.008 CNN (see `results/final/log.txt`).
- `results/small/`: an earlier development run. It used the same data, hand-picked
  hyperparameters and a 15-epoch cap. Only the capacity sweep and the learning curve
  (data scaling) come from it.

## Key numbers

**Logical error rate, d=3, 1M test shots** (MLP/CNN: mean ± std over 3 seeds):

| p | MWPM | MLP | CNN | LogReg | Always-0 |
|---|---|---|---|---|---|
| 0.003 | 0.00663 | **0.00591 ± 0.00002** | 0.00605 ± 0.00011 | 0.0787 | 0.0652 |
| 0.005 | 0.01752 | **0.01579 ± 0.00009** | 0.01582 ± 0.00016 | 0.1171 | 0.1041 |
| 0.008 | 0.04052 | **0.03684 ± 0.00013** | 0.03723 ± 0.00019 | 0.1658 | 0.1564 |

At d=3 both networks beat MWPM by 8-11% at every noise rate.

**Logical error rate, d=5, 1M test shots** (seed 0; `aug` = trained on a mixture of all three noise rates):

| p | MWPM | MLP | CNN | MLP aug | CNN aug | best / MWPM |
|---|---|---|---|---|---|---|
| 0.003 | **0.00331** | 0.00620 | 0.00436 | 0.00451 | 0.00365 | 1.10x |
| 0.005 | **0.01418** | 0.02066 | 0.01615 | 0.02034 | 0.01642 | 1.14x |
| 0.008 | **0.04905** | 0.07054 | 0.07449 (time cap) | 0.07193 | 0.05986 | 1.22x |

Seeds at d=5, p=0.005: MLP 0.02059 ± 0.00048, CNN 0.01803 ± 0.00196.

**Data, not capacity, limits d=5.**
- A wider MLP drives training error down to MWPM's level, but test error plateaus near 0.028 (`small/figures/capacity.png`).
- Training to convergence with tuned hyperparameters, instead of a 15-epoch cap, cuts d=5, p=0.003 error by 20% (MLP) and 45% (CNN).
- **PROJECTED:** power-law fits to the learning curve cross MWPM at about 6-7M samples (MLP) and
  9-14M (CNN) at d=5, p=0.005 (`final/metrics/projection.json`). This assumes no error floor
  (optimistic). The fitted points were capped (pessimistic).

**Noise drift (d=5).**
- MWPM stays within 7% of the correctly calibrated value for any calibration/test pair.
- The MLP trained at p=0.003 is 34-36% worse than the best model at higher p.
- Training at higher p transfers *down* well. Mixture (`aug`) models stay within 4.2% of the best
  single-rate model at every p.

**Physical-fault attack (d=5, p=0.005, 1000 samples).**
- One worst-case fault breaks the networks on 60-62% of samples, against 44% for MWPM's own
  exhaustive worst fault.
- Two faults break the networks on 96-100%.
- Random faults are mild (+1-3 points at k=1).
- Noise augmentation gives no protection.
- At d=3, two faults break every decoder, including MWPM. That is a code-distance property.

## Limitations

- d=5 uses one seed per configuration except at p=0.005, where the CNN's seed spread is large.
- Four d=5 runs stopped on the wall-clock budget. Their numbers are pessimistic.
- Several tuned values sit on the grid edge (dropout 0.2 for both MLPs, learning rate 3e-3).
- MWPM is attacked exhaustively only at k=1. Its k>=2 numbers are transfer attacks.
- One noise model (uniform circuit-level depolarizing), codes up to d=5, and simulated data only.
