"""Training loop and evaluation routines: top-1 accuracy and attack success rate."""

import torch
import torch.nn as nn
import torch.optim as optim

from . import config


def train_model(model, train_loader, num_epochs: int = None, verbose: bool = True):
    if num_epochs is None:
        num_epochs = config.NUM_EPOCHS

    optimizer = optim.SGD(
        model.parameters(),
        lr=config.LEARNING_RATE,
        momentum=config.MOMENTUM,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=config.LR_MILESTONES, gamma=config.LR_GAMMA
    )
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(num_epochs):
        running_loss, correct, total = 0.0, 0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(config.DEVICE), labels.to(config.DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        scheduler.step()

        if verbose and ((epoch + 1) % 10 == 0 or epoch == num_epochs - 1):
            acc = 100.0 * correct / total
            avg_loss = running_loss / total
            print(f"    Epoch [{epoch + 1}/{num_epochs}] "
                  f"Loss: {avg_loss:.4f} Acc: {acc:.2f}%")
    return model


@torch.no_grad()
def evaluate(model, dataloader) -> float:
    model.eval()
    correct, total = 0, 0
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(config.DEVICE), labels.to(config.DEVICE)
        outputs = model(inputs)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return 100.0 * correct / total


@torch.no_grad()
def evaluate_asr(model, triggered_loader) -> float:
    model.eval()
    target_preds, total = 0, 0
    for inputs, _ in triggered_loader:
        inputs = inputs.to(config.DEVICE)
        outputs = model(inputs)
        _, predicted = outputs.max(1)
        target_preds += (predicted == config.TARGET_CLASS).sum().item()
        total += inputs.size(0)
    return 100.0 * target_preds / total
