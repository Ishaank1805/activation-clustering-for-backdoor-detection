"""Plotting: trigger examples, attack-summary bars, clustering projection, and repair-summary bars."""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

from . import config
from .data import stamp_trigger

_ACC_COLOR = "#2196F3"
_ASR_COLOR = "#F44336"


def _bar_chart(models, clean_accs, asrs, title, path):
    fig, ax = plt.subplots(figsize=(max(8, 3 * len(models)), 5))
    x = np.arange(len(models))
    width = 0.30
    b1 = ax.bar(x - width / 2, clean_accs, width,
                label="Clean Test Accuracy", color=_ACC_COLOR, edgecolor="white")
    b2 = ax.bar(x + width / 2, asrs, width,
                label="Attack Success Rate", color=_ASR_COLOR, edgecolor="white")

    ax.set_ylabel("Percentage (%)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1,
                    f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {os.path.basename(path)}")


def plot_attack_summary(metrics, out_dir=config.OUTPUT_DIR):
    _bar_chart(
        ["Clean Baseline", "Poisoned"],
        [metrics["clean_acc_clean"], metrics["poisoned_acc_clean"]],
        [metrics["clean_asr"], metrics["poisoned_asr"]],
        "Attack Summary",
        os.path.join(out_dir, "attack_summary.png"),
    )


def plot_repair_summary(metrics, out_dir=config.OUTPUT_DIR):
    _bar_chart(
        ["Clean Baseline", "Poisoned", "Repaired"],
        [metrics["clean_acc_clean"], metrics["poisoned_acc_clean"], metrics["repaired_acc_clean"]],
        [metrics["clean_asr"], metrics["poisoned_asr"], metrics["repaired_asr"]],
        "Repair Summary: Clean vs Poisoned vs Repaired",
        os.path.join(out_dir, "repair_summary.png"),
    )


def plot_clustering(detection, out_dir=config.OUTPUT_DIR):
    pca_2d = PCA(n_components=2)
    features_2d = pca_2d.fit_transform(detection.features_reduced)
    labels = detection.cluster_labels
    truth = detection.is_actually_poisoned
    sizes = detection.cluster_sizes
    n_clean = sum(1 for x in truth if not x)
    n_pois = sum(truth)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors_cluster = ["#2196F3" if c == 0 else "#FF5722" for c in labels]
    axes[0].scatter(features_2d[:, 0], features_2d[:, 1], c=colors_cluster, alpha=0.5, s=8)
    axes[0].set_title("Cluster Assignment", fontsize=13)
    axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
    axes[0].legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2196F3",
               markersize=8, label=f"Cluster 0 (n={sizes[0]})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#FF5722",
               markersize=8, label=f"Cluster 1 (n={sizes[1]})"),
    ], loc="best")

    colors_truth = ["#4CAF50" if not p else "#F44336" for p in truth]
    axes[1].scatter(features_2d[:, 0], features_2d[:, 1], c=colors_truth, alpha=0.5, s=8)
    axes[1].set_title("Ground Truth (Clean vs Poisoned)", fontsize=13)
    axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
    axes[1].legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4CAF50",
               markersize=8, label=f"Clean ({n_clean})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#F44336",
               markersize=8, label=f"Poisoned ({n_pois})"),
    ], loc="best")

    plt.tight_layout()
    path = os.path.join(out_dir, "clustering_visualization.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {os.path.basename(path)}")


def plot_trigger_examples(bundle, out_dir=config.OUTPUT_DIR):
    test_dataset = bundle.test_dataset
    sample_idx = [
        i for i in range(len(test_dataset))
        if test_dataset[i][1] != config.TARGET_CLASS
    ][:2]

    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for i, idx in enumerate(sample_idx):
        img, label = test_dataset[idx]
        axes[2 * i].imshow(img.permute(1, 2, 0).numpy())
        axes[2 * i].set_title(f"Clean ({config.CIFAR_CLASSES[label]})", fontsize=10)
        axes[2 * i].axis("off")

        triggered = stamp_trigger(img)
        axes[2 * i + 1].imshow(triggered.permute(1, 2, 0).numpy())
        axes[2 * i + 1].set_title(
            f"Triggered to {config.CIFAR_CLASSES[config.TARGET_CLASS]}", fontsize=10
        )
        axes[2 * i + 1].axis("off")

    plt.suptitle("Trigger Examples", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(out_dir, "trigger_examples.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {os.path.basename(path)}")
