"""Activation-clustering poison detection: penultimate features to FastICA to k-means, scored by precision/recall/F1."""

from dataclasses import dataclass
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FastICA
from sklearn.cluster import KMeans
from sklearn.metrics import precision_score, recall_score, f1_score

from . import config
from .data import PoisonedDataset


@dataclass
class DetectionResult:
    target_indices_in_train: List[int]
    is_actually_poisoned: List[bool]
    cluster_labels: np.ndarray
    suspicious_cluster: int
    cluster_sizes: List[int]
    features_reduced: np.ndarray
    precision: float
    recall: float
    f1: float


def _collect_target_label_indices(bundle):
    target_indices_in_train: List[int] = []
    is_actually_poisoned: List[bool] = []
    targets = bundle.train_no_aug.targets
    for idx in bundle.train_indices:
        original_label = targets[idx]
        observed_label = (
            config.TARGET_CLASS if idx in bundle.poison_indices else original_label
        )
        if observed_label == config.TARGET_CLASS:
            target_indices_in_train.append(idx)
            is_actually_poisoned.append(idx in bundle.poison_indices)
    return target_indices_in_train, is_actually_poisoned


def _extract_penultimate_features(model, bundle, target_indices_in_train) -> np.ndarray:
    features_list = []

    def hook_fn(_module, _inp, output):
        features_list.append(output.detach().cpu())

    hook = model.avgpool.register_forward_hook(hook_fn)

    subset = PoisonedDataset(
        bundle.train_no_aug,
        target_indices_in_train,
        poison_indices=bundle.poison_indices,
        apply_trigger=True,
    )
    loader = DataLoader(subset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2)

    model.eval()
    with torch.no_grad():
        for inputs, _ in loader:
            _ = model(inputs.to(config.DEVICE))

    hook.remove()
    feats = torch.cat(features_list, dim=0).squeeze()
    return feats.numpy()


def run_activation_clustering(model, bundle) -> DetectionResult:
    print("\nExtracting penultimate-layer features (observed target label)...")
    target_indices_in_train, is_actually_poisoned = _collect_target_label_indices(bundle)
    print(f"  Samples with observed target label: {len(target_indices_in_train)}")
    print(f"    - Actually poisoned:      {sum(is_actually_poisoned)}")
    print(f"    - Genuinely target class: {sum(1 for x in is_actually_poisoned if not x)}")

    features_np = _extract_penultimate_features(model, bundle, target_indices_in_train)
    print(f"  Feature shape: {features_np.shape}")

    features_std = StandardScaler().fit_transform(features_np)

    n_comp = min(config.ICA_COMPONENTS, features_std.shape[1])
    print(f"\nApplying FastICA (n_components={n_comp})...")
    ica = FastICA(n_components=n_comp, max_iter=1000, random_state=config.SEED)
    features_reduced = ica.fit_transform(features_std)

    print(f"Clustering with k-means (k=2, n_init={config.KMEANS_RESTARTS})...")
    kmeans = KMeans(n_clusters=2, n_init=config.KMEANS_RESTARTS, random_state=config.SEED)
    cluster_labels = kmeans.fit_predict(features_reduced)

    cluster_sizes = [int(np.sum(cluster_labels == c)) for c in range(2)]
    suspicious_cluster = int(np.argmin(cluster_sizes))
    print(f"  Cluster 0 size: {cluster_sizes[0]}")
    print(f"  Cluster 1 size: {cluster_sizes[1]}")
    print(f"  Suspicious cluster: {suspicious_cluster} "
          f"(size {cluster_sizes[suspicious_cluster]})")

    y_true = np.array(is_actually_poisoned)
    y_pred = (cluster_labels == suspicious_cluster)
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    print(f"\n  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")

    return DetectionResult(
        target_indices_in_train=target_indices_in_train,
        is_actually_poisoned=is_actually_poisoned,
        cluster_labels=cluster_labels,
        suspicious_cluster=suspicious_cluster,
        cluster_sizes=cluster_sizes,
        features_reduced=features_reduced,
        precision=precision,
        recall=recall,
        f1=f1,
    )
