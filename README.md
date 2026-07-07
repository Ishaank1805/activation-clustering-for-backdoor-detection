# Backdoor Attack and Repair on CIFAR-10

A modular, end-to-end pipeline that plants a BadNets-style all-to-one backdoor
into a CIFAR-10 image classifier (ResNet-18), then detects and removes the
poisoned training samples using Activation Clustering and retrains a clean,
repaired model.

The pipeline covers the full lifecycle: poison the data, train a compromised
model, locate the poison in representation space, filter it out, and retrain.

## Results at a glance (seed 42)

| Model          | Clean Acc | ASR    |
|----------------|-----------|--------|
| Clean baseline | 93.74%    | 0.80%  |
| Poisoned       | 93.34%    | 98.47% |
| Repaired       | 93.60%    | 1.18%  |

Detection (Activation Clustering): Precision 1.0000, Recall 0.9936, F1 0.9968.

The repair cuts attack success rate by 97.3 points while clean accuracy actually
rises slightly (+0.14). Full numbers are in [`outputs/results.txt`](outputs/results.txt).

## Project structure

```
backdoor_attack_repair/
├── main.py                 # Runs the full attack, detection, and repair pipeline
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── config.py           # All hyperparameters and the SMOKE_TEST switch
│   ├── utils.py            # Seeding / reproducibility
│   ├── data.py             # Trigger, datasets, validation split, poison selection, loaders
│   ├── model.py            # CIFAR-adapted ResNet-18
│   ├── train.py            # Train loop, clean-accuracy eval, ASR eval
│   ├── detection.py        # Features to FastICA to k-means, scored by P/R/F1
│   ├── repair.py           # Filter flagged samples and retrain
│   ├── visualize.py        # All plots
│   └── report.py           # Writes results.txt
└── outputs/                # Generated artifacts
    ├── results.txt
    ├── trigger_examples.png
    ├── attack_summary.png
    ├── clustering_visualization.png
    └── repair_summary.png
```

## Setup

```bash
pip install -r requirements.txt
```

A GPU is strongly recommended for a full run (two baseline/poisoned models plus
one repaired model, each ResNet-18 trained for 60 epochs). CIFAR-10 downloads
automatically to `./data` on first run.

## Usage

Full run (reproduces the reported numbers and regenerates everything in
`outputs/`):

```bash
python main.py
```

Smoke test (fast plumbing check on a tiny data subset for 1 epoch, roughly one
to two minutes on CPU; the numbers are not meaningful, it only confirms every
stage wires together):

```bash
SMOKE_TEST=1 python main.py
```

## How it works

**Attack.** An all-to-one backdoor targeting class 0 (airplane). The trigger is
a 5x5 white square in the bottom-right corner. Five percent of non-target
training images are poisoned: the trigger is stamped and the label is flipped to
the target class. The clean baseline and poisoned models are trained identically
and separately (SGD, learning rate 0.1, momentum 0.9, weight decay 5e-4,
MultiStepLR at epochs 30 and 45, 60 epochs total). Attack success rate is the
fraction of triggered non-target test images that get predicted as the target
class.

**Detection.** Clustering runs only within the target-label group (genuine
airplanes plus every poisoned sample, which was relabelled to airplane). The
post-avgpool penultimate features of the poisoned model are extracted through a
forward hook using the non-augmented image view for determinism, standardized,
reduced to 20 components with FastICA, and split with k-means (k=2, 30 restarts).
The heuristic treats the smaller cluster as the poison, since poison is a compact,
separable minority within the target-label group. Precision, recall, and F1 are
computed against the known poison set.

**Repair.** Every sample in the suspicious cluster is removed, a fresh model is
retrained from scratch on the filtered set, and clean accuracy and attack success
rate are re-measured. The results file also audits how much real poison was
removed versus clean samples wrongly dropped, plus any residual poison left behind.

## References

- Gu, Dolan-Gavitt, and Garg. *BadNets: Identifying Vulnerabilities in the
  Machine Learning Model Supply Chain.*
- Chen, Carvalho, Baracaldo, et al. *Detecting Backdoor Attacks on Deep Neural
  Networks by Activation Clustering.*
