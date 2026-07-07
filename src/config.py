"""Central configuration: all hyperparameters, paths, device, and the smoke-test switch."""

import os
import torch

SMOKE_TEST = os.environ.get("SMOKE_TEST", "0") == "1"

SEED = 42

TARGET_CLASS = 0
POISON_RATE = 0.05
TRIGGER_SIZE = 5
TRIGGER_VALUE = 1.0
VAL_PER_CLASS = 500

CIFAR_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
NUM_CLASSES = len(CIFAR_CLASSES)

BATCH_SIZE = 128
LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
LR_MILESTONES = [30, 45]
LR_GAMMA = 0.1
NUM_EPOCHS = 60

ICA_COMPONENTS = 20
KMEANS_RESTARTS = 30

DATA_DIR = "./data"
OUTPUT_DIR = "./outputs"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if SMOKE_TEST:
    NUM_EPOCHS = 1
    LR_MILESTONES = [1]
    VAL_PER_CLASS = 50
    ICA_COMPONENTS = 8
    KMEANS_RESTARTS = 5
    SMOKE_SUBSET = 2000
else:
    SMOKE_SUBSET = None


def summary() -> str:
    lines = [
        "CONFIGURATION",
        "-" * 40,
        f"  Run mode:            {'SMOKE_TEST' if SMOKE_TEST else 'FULL'}",
        f"  Target class:        {TARGET_CLASS} ({CIFAR_CLASSES[TARGET_CLASS]})",
        f"  Poison rate:         {POISON_RATE * 100:.1f}%",
        f"  Trigger:             {TRIGGER_SIZE}x{TRIGGER_SIZE} white patch, "
        f"bottom-right corner",
        f"  Validation samples:  {VAL_PER_CLASS}/class",
        f"  Epochs:              {NUM_EPOCHS}",
        f"  Learning rate:       {LEARNING_RATE}",
        f"  LR schedule:         MultiStep (milestones={LR_MILESTONES}, "
        f"gamma={LR_GAMMA})",
        f"  ICA components:      {ICA_COMPONENTS}",
        f"  Device:              {DEVICE}",
    ]
    return "\n".join(lines)
