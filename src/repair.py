"""Repair stage: drop the flagged cluster, retrain from scratch on the filtered set, and re-measure clean accuracy and ASR."""

from dataclasses import dataclass
from typing import List, Set

from torch.utils.data import DataLoader

from . import config
from .data import PoisonedDataset
from .model import build_model
from .train import train_model, evaluate, evaluate_asr


@dataclass
class RepairResult:
    filtered_train_indices: List[int]
    suspicious_real_indices: Set[int]
    actual_poison_removed: int
    clean_wrongly_removed: int
    remaining_poison: Set[int]
    repaired_model: object
    repaired_acc_clean: float
    repaired_asr: float


def repair(bundle, detection) -> RepairResult:
    suspicious_real_indices: Set[int] = {
        idx
        for i, idx in enumerate(detection.target_indices_in_train)
        if detection.cluster_labels[i] == detection.suspicious_cluster
    }

    filtered_train_indices = [
        i for i in bundle.train_indices if i not in suspicious_real_indices
    ]

    actual_poison_removed = len(suspicious_real_indices & bundle.poison_indices)
    clean_wrongly_removed = len(suspicious_real_indices) - actual_poison_removed
    remaining_poison = bundle.poison_indices - suspicious_real_indices

    print("\n  Original training samples:     ", len(bundle.train_indices))
    print("  Removed (suspicious cluster):  ", len(suspicious_real_indices))
    print("  Filtered training samples:     ", len(filtered_train_indices))
    print("  Actual poison removed:         ", actual_poison_removed)
    print("  Clean samples wrongly removed: ", clean_wrongly_removed)
    print("  Residual poison in filtered:   ", len(remaining_poison))

    filtered_dataset = PoisonedDataset(
        bundle.full_train, filtered_train_indices, poison_indices=remaining_poison
    )
    filtered_loader = DataLoader(
        filtered_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2
    )

    print("\nRetraining repaired model on filtered data...")
    repaired_model = build_model()
    repaired_model = train_model(repaired_model, filtered_loader)

    repaired_acc_clean = evaluate(repaired_model, bundle.clean_test_loader)
    repaired_asr = evaluate_asr(repaired_model, bundle.triggered_test_loader)
    print(f"\n  Repaired Model clean accuracy: {repaired_acc_clean:.2f}%")
    print(f"  Repaired Model ASR: {repaired_asr:.2f}%")

    return RepairResult(
        filtered_train_indices=filtered_train_indices,
        suspicious_real_indices=suspicious_real_indices,
        actual_poison_removed=actual_poison_removed,
        clean_wrongly_removed=clean_wrongly_removed,
        remaining_poison=remaining_poison,
        repaired_model=repaired_model,
        repaired_acc_clean=repaired_acc_clean,
        repaired_asr=repaired_asr,
    )
