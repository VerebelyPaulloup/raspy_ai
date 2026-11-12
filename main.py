import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from training.train_test import training_loop
from utils.MLP import MLP
from utils.metric_and_matrix import compute_confusion_matrix, metrics_from_cm

import os
import argparse
import

def config():
    parser = argparse.ArgumentParser()

    pass


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

    train_ds = datasets.MNIST("dataset", train=True, download=True, transform=tf)
    test_ds = datasets.MNIST("dataset", train=False, download=True, transform=tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    model = MLP()

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    training_loop(model, loss_fn, optimizer, EPOCHS, train_loader, test_loader, device=device)

    confusion_matrix = compute_confusion_matrix(model, test_loader, num_classes=10, device=device)
    accuracy, *_ = metrics_from_cm(confusion_matrix)
    print(f"Test accuracy: {accuracy:.2%}")


if __name__ == "__main__":
    main()
