"""Shared code for HW3: data loading, models, and training functions."""

import random
import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix
from PIL import Image


# Settings 

DATA_DIR = "./data"
SEED = 42

# Pick the fastest available hardware: NVIDIA GPU, Apple GPU, or CPU
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"


def set_seed(seed=SEED):
    # Fix all random seeds so every run gives the same results
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Data 

def channel_stats(images):
    # Return the mean and std of each color channel (R, G, B). Values are scaled to [0, 1] first.
    mean = []
    std = []
    for c in range(3):
        channel = images[:, :, :, c].astype(np.float32) / 255.0
        mean.append(float(channel.mean()))
        std.append(float(channel.std()))
    return mean, std


def load_cifar10(train_transform=None):
    # Normalization statistics are computed from the training set only
    train_raw = datasets.CIFAR10(root=DATA_DIR, train=True, download=True)
    mean, std = channel_stats(train_raw.data)

    # Default transform: tensor in [0, 1], then normalize each channel
    base_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    if train_transform is None:
        train_transform = base_transform
    train_set = datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=train_transform)
    test_set = datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=base_transform)
    return train_set, test_set, mean, std


# Models 

class MLP(nn.Module):
    #Fully connected network: flatten the image, then Linear+ReLU layers, then 10 outputs. 
    #hidden_sizes: number of neurons in each hidden layer, e.g. [1024, 512].
    def __init__(self, hidden_sizes):
        super().__init__()
        layers = [nn.Flatten()]          # (batch, 3, 32, 32) -> (batch, 3072)
        in_size = 3 * 32 * 32
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h                  # next layer's input = this layer's output
        layers.append(nn.Linear(in_size, 10))   # one output (logit) per class
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def conv_block(in_ch, out_ch):
    # One convolutional block: 3x3 conv -> BatchNorm -> ReLU -> 2x2 max pool.
    # Channels go from in_ch to out_ch and the image size is halved.
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )


class CNN(nn.Module):
    # Convolutional network: 3 conv blocks, then flatten and 2 fully connected layers.
    def __init__(self, base_channels, fc_size=256, dropout=0):
        super().__init__()
        c = base_channels
        self.block1 = conv_block(3, c)            # 32x32 -> 16x16
        self.block2 = conv_block(c, 2 * c)        # 16x16 -> 8x8
        self.block3 = conv_block(2 * c, 4 * c)    # 8x8 -> 4x4
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * c * 4 * 4, fc_size),
            nn.ReLU(),
            nn.Dropout(dropout),                  # dropout=0 means no dropout
            nn.Linear(fc_size, 10)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)


def count_params(model):
    # Count the total number of parameters in a model.
    total = 0
    for p in model.parameters():
        total += p.numel()
    return total


# Training and evaluation 

def train_one_epoch(model, loader, optimizer, criterion):
    # Train the model for one epoch on the given data loader, using the specified optimizer and loss criterion.
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()                 # clear gradients from the previous batch
        outputs = model(images)               # forward pass
        loss = criterion(outputs, labels)
        loss.backward()                       # compute gradients
        optimizer.step()                      # update weights
        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, 100 * correct / total


def evaluate(model, loader, criterion):
    # Evaluate the model on the given data loader, using the specified loss criterion.
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():                     # no gradients needed for evaluation
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, 100 * correct / total


def fit(model, train_loader, val_loader, epochs, lr, weight_decay=0, verbose=True, optimizer=None):
    # Train the model for the specified number of epochs, using the given data loaders, learning rate, and weight decay.
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    if optimizer is None:
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)   # weight_decay=0 is plain Adam
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time": []}
    for epoch in range(epochs):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        epoch_time = time.time() - start      # time of the training pass only
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["epoch_time"].append(epoch_time)
        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} | train loss {train_loss:.3f}, acc {train_acc:.1f}% "
                  f"| val loss {val_loss:.3f}, acc {val_acc:.1f}% | {epoch_time:.1f}s")
    return history


def cross_validate(train_set, model_type, size, lr, epochs, k=3):
    # Perform k-fold cross-validation on the training set, using the specified model type, size, learning rate, and number of epochs.
    # Returns the mean and std of validation accuracy across folds, and the mean training time per fold.
    set_seed()  # ensure reproducibility
    kfold = KFold(n_splits=k, shuffle=True, random_state=SEED)
    fold_accs = []
    fold_times = []
    for train_idx, val_idx in kfold.split(np.arange(len(train_set))):
        train_loader = DataLoader(Subset(train_set, train_idx), batch_size=128, shuffle=True)
        val_loader = DataLoader(Subset(train_set, val_idx), batch_size=256, shuffle=False)
        # A fresh model for every fold
        if model_type == "mlp":
            model = MLP(size)
        else:
            model = CNN(size)
        history = fit(model, train_loader, val_loader, epochs, lr, verbose=False)
        fold_accs.append(history["val_acc"][-1])           # accuracy after the last epoch
        fold_times.append(np.mean(history["epoch_time"]))
    return np.mean(fold_accs), np.std(fold_accs), np.mean(fold_times)


# Evaluation helpers 

def get_predictions(model, loader):
    # Predicted class for every image in the loader, in order
    model.eval()
    preds = []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            preds.append(outputs.argmax(dim=1).cpu())
    return torch.cat(preds).numpy()


def plot_confusion_matrix(ax, cm, classes, title):
    # Rows are true classes, columns are predicted classes
    ax.imshow(cm, cmap="Blues")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
