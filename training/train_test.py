import torch
import torch.nn as nn
from tqdm import tqdm
from typing import Dict, Optional
from pathlib import Path

from utils.metric_and_matrix import plot_loss

def train_one_epoch(model: nn.Module, loss_fn, optimizer: torch.optim.Optimizer,
                    loader: torch.utils.data.DataLoader, device):
    model.train()
    total = 0.0
    for x, y in tqdm(loader, desc="train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)

@torch.no_grad()
def eval_model(model: nn.Module, loss_fn, loader: torch.utils.data.DataLoader, device):
    model.eval()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        total += loss_fn(model(x), y).item()
    return total / len(loader)

def training_loop(model: nn.Module, loss_fn, optimizer: torch.optim.Optimizer, n_epochs: int,
                  train_loader: torch.utils.data.DataLoader,
                  val_loader: torch.utils.data.DataLoader, device:str="cpu",
                  plot_path:Optional[str]=None, show_plot:bool=False, save_path:Optional[str]= None):

    model.to(device)
    best_vloss = float("inf")
    train_losses, val_losses = [], []
    try:
        for epoch in range(n_epochs):
            loss = train_one_epoch(model, loss_fn, optimizer, train_loader, device)
            vloss = eval_model(model, loss_fn, val_loader, device)
            train_losses.append(loss)
            val_losses.append(vloss)
            print(f"epoch {epoch + 1}/{n_epochs}  train={loss:.4f}  val={vloss:.4f}")
            if vloss < best_vloss:
                best_vloss = vloss
                torch.save(model.state_dict(), f"{save_path}/best_epoch.pt")
            torch.save(model.state_dict(), f"{save_path}last_epoch.pt")
    except KeyboardInterrupt:
        print(f"\nEntraînement interrompu après {len(train_losses)} epoch(s)")
    finally:
        if train_losses:
            plot_loss(train_losses, val_losses, save_path=plot_path, show=show_plot)
    return train_losses, val_losses
