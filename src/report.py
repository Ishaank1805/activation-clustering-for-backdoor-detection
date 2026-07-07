"""Writes the formatted results.txt summarizing configuration, attack, detection, repair, and conclusion."""

import os

from . import config


def write_results(bundle, metrics, detection, repair_res, out_dir=config.OUTPUT_DIR):
    L = []
    add = L.append

    add("=" * 70)
    add("BACKDOOR ATTACK AND REPAIR ON CIFAR-10")
    add("=" * 70)
    add("")
    add(config.summary())
    add(f"  Poisoned samples:    {bundle.num_poison}")
    add(f"  Training samples:    {len(bundle.train_indices)}")

    add("")
    add("=" * 70)
    add("BACKDOOR ATTACK")
    add("=" * 70)
    add("")
    add(f"  {'Model':<20} {'Clean Acc':>12} {'ASR':>12}")
    add(f"  {'-' * 44}")
    add(f"  {'Clean Baseline':<20} {metrics['clean_acc_clean']:>11.2f}% "
        f"{metrics['clean_asr']:>11.2f}%")
    add(f"  {'Poisoned':<20} {metrics['poisoned_acc_clean']:>11.2f}% "
        f"{metrics['poisoned_asr']:>11.2f}%")

    n_pois = sum(detection.is_actually_poisoned)
    n_clean = sum(1 for x in detection.is_actually_poisoned if not x)
    add("")
    add("=" * 70)
    add("ACTIVATION CLUSTERING DETECTION")
    add("=" * 70)
    add("")
    add(f"  Samples with observed target label: {len(detection.target_indices_in_train)}")
    add(f"    - Genuinely target class:         {n_clean}")
    add(f"    - Actually poisoned:              {n_pois}")
    add("")
    add(f"  Cluster 0 size: {detection.cluster_sizes[0]}")
    add(f"  Cluster 1 size: {detection.cluster_sizes[1]}")
    add(f"  Suspicious cluster: {detection.suspicious_cluster} "
        f"(size {detection.cluster_sizes[detection.suspicious_cluster]})")
    add("")
    add(f"  Precision:  {detection.precision:.4f}")
    add(f"  Recall:     {detection.recall:.4f}")
    add(f"  F1 Score:   {detection.f1:.4f}")

    add("")
    add("=" * 70)
    add("MODEL REPAIR")
    add("=" * 70)
    add("")
    add(f"  Removed (suspicious cluster):   {len(repair_res.suspicious_real_indices)}")
    add(f"  Actual poison removed:          {repair_res.actual_poison_removed}")
    add(f"  Clean samples wrongly removed:  {repair_res.clean_wrongly_removed}")
    add(f"  Remaining training samples:     {len(repair_res.filtered_train_indices)}")
    add(f"  Residual poison in filtered:    {len(repair_res.remaining_poison)}")
    add("")
    add(f"  {'Model':<20} {'Clean Acc':>12} {'ASR':>12}")
    add(f"  {'-' * 44}")
    add(f"  {'Clean Baseline':<20} {metrics['clean_acc_clean']:>11.2f}% "
        f"{metrics['clean_asr']:>11.2f}%")
    add(f"  {'Poisoned':<20} {metrics['poisoned_acc_clean']:>11.2f}% "
        f"{metrics['poisoned_asr']:>11.2f}%")
    add(f"  {'Repaired':<20} {metrics['repaired_acc_clean']:>11.2f}% "
        f"{metrics['repaired_asr']:>11.2f}%")

    acc_change = metrics["repaired_acc_clean"] - metrics["clean_acc_clean"]
    asr_drop = metrics["poisoned_asr"] - metrics["repaired_asr"]
    add("")
    add("=" * 70)
    add("CONCLUSION")
    add("=" * 70)
    add("")
    add(f"  ASR reduced by:           {asr_drop:.2f} percentage points")
    add(f"  Clean accuracy change:    {acc_change:+.2f} percentage points")
    add("")
    add("  Visualizations saved:")
    for name in ("attack_summary.png", "clustering_visualization.png",
                 "repair_summary.png", "trigger_examples.png"):
        add(f"    - {os.path.join(out_dir, name)}")

    text = "\n".join(L)
    with open(os.path.join(out_dir, "results.txt"), "w") as f:
        f.write(text)
    print(f"\nResults written to {os.path.join(out_dir, 'results.txt')}")
    return text
