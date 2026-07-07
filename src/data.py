"""Data pipeline: trigger stamping, poisoned/triggered datasets, validation split, poison selection, and loaders."""

from dataclasses import dataclass
import random
from typing import List, Optional, Set

import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms

from . import config


def stamp_trigger(img_tensor: torch.Tensor) -> torch.Tensor:
    triggered = img_tensor.clone()
    s = config.TRIGGER_SIZE
    triggered[:, -s:, -s:] = config.TRIGGER_VALUE
    return triggered


class PoisonedDataset(Dataset):
    def __init__(
        self,
        base_dataset: Dataset,
        indices,
        poison_indices: Optional[Set[int]] = None,
        target_class: int = config.TARGET_CLASS,
        apply_trigger: bool = True,
    ):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.poison_set = set(poison_indices) if poison_indices else set()
        self.target_class = target_class
        self.apply_trigger = apply_trigger

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        img, label = self.base_dataset[real_idx]
        if real_idx in self.poison_set and self.apply_trigger:
            img = stamp_trigger(img)
            label = self.target_class
        return img, label


class TriggeredTestDataset(Dataset):
    def __init__(self, base_dataset: Dataset, target_class: int = config.TARGET_CLASS):
        self.base_dataset = base_dataset
        self.target_class = target_class
        self.indices = [
            i for i in range(len(base_dataset))
            if base_dataset[i][1] != target_class
        ]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx):
        img, label = self.base_dataset[self.indices[idx]]
        img = stamp_trigger(img)
        return img, label


@dataclass
class DataBundle:
    full_train: Dataset
    train_no_aug: Dataset
    test_dataset: Dataset
    train_indices: List[int]
    val_indices: List[int]
    poison_indices: Set[int]
    num_poison: int
    non_target_train: List[int]
    clean_train_loader: DataLoader
    poisoned_train_loader: DataLoader
    clean_test_loader: DataLoader
    triggered_test_loader: DataLoader


def _transforms():
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    transform_test = transforms.Compose([transforms.ToTensor()])
    return transform_train, transform_test


def build_datasets() -> DataBundle:
    transform_train, transform_test = _transforms()

    print("Loading CIFAR-10...")
    full_train = torchvision.datasets.CIFAR10(
        root=config.DATA_DIR, train=True, download=True, transform=transform_train
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=config.DATA_DIR, train=False, download=True, transform=transform_test
    )
    train_no_aug = torchvision.datasets.CIFAR10(
        root=config.DATA_DIR, train=True, download=True, transform=transform_test
    )

    print("Creating balanced validation split...")
    label_indices = {c: [] for c in range(config.NUM_CLASSES)}
    for idx, label in enumerate(full_train.targets):
        label_indices[label].append(idx)

    val_indices: List[int] = []
    train_indices: List[int] = []
    for c in range(config.NUM_CLASSES):
        idxs = label_indices[c]
        random.shuffle(idxs)
        val_indices.extend(idxs[: config.VAL_PER_CLASS])
        train_indices.extend(idxs[config.VAL_PER_CLASS:])

    if config.SMOKE_SUBSET is not None:
        random.shuffle(train_indices)
        train_indices = train_indices[: config.SMOKE_SUBSET]

    print(f"  Training samples:   {len(train_indices)}")
    print(f"  Validation samples: {len(val_indices)}")

    print("Selecting poison samples...")
    non_target_train = [
        i for i in train_indices if full_train.targets[i] != config.TARGET_CLASS
    ]
    num_poison = int(len(non_target_train) * config.POISON_RATE)
    num_poison = max(num_poison, 2) if config.SMOKE_TEST else num_poison
    poison_indices = set(random.sample(non_target_train, num_poison))
    print(f"  Non-target training samples: {len(non_target_train)}")
    print(f"  Poisoned samples: {num_poison} ({config.POISON_RATE * 100:.1f}%)")

    clean_train_dataset = PoisonedDataset(full_train, train_indices, poison_indices=None)
    poisoned_train_dataset = PoisonedDataset(
        full_train, train_indices, poison_indices=poison_indices
    )
    triggered_test_dataset = TriggeredTestDataset(test_dataset)

    nw = 2
    clean_train_loader = DataLoader(
        clean_train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=nw
    )
    poisoned_train_loader = DataLoader(
        poisoned_train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=nw
    )
    clean_test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=nw
    )
    triggered_test_loader = DataLoader(
        triggered_test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=nw
    )

    return DataBundle(
        full_train=full_train,
        train_no_aug=train_no_aug,
        test_dataset=test_dataset,
        train_indices=train_indices,
        val_indices=val_indices,
        poison_indices=poison_indices,
        num_poison=num_poison,
        non_target_train=non_target_train,
        clean_train_loader=clean_train_loader,
        poisoned_train_loader=poisoned_train_loader,
        clean_test_loader=clean_test_loader,
        triggered_test_loader=triggered_test_loader,
    )
