import torch
import torch.nn as nn
from tqdm import tqdm
from typing import Dict, Optional
from pathlib import Path

from utils.metric_and_matrix import plot_accuracy, plot_loss

def train_one_epoch(model: nn.Module, loss_fn, optimizer: torch.optim.Optimizer,
                    loader: torch.utils.data.DataLoader, device, desc: str = "train"):
    model.train()
    total, correct, count = 0.0, 0, 0
    bar = tqdm(loader, desc=desc, leave=False)
    for x, y in bar:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        total += loss.item()
        correct += (out.argmax(dim=1) == y).sum().item()
        count += y.numel()
        bar.set_postfix(loss=f"{total / (bar.n + 1):.4f}", acc=f"{correct / count:.2%}")
    return total / len(loader), correct / count

@torch.no_grad()
def eval_model(model: nn.Module, loss_fn, loader: torch.utils.data.DataLoader, device, desc: str = "val"):
    model.eval()
    total, correct, count = 0.0, 0, 0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x, y = x.to(device), y.to(device)
        out = model(x)
        total += loss_fn(out, y).item()
        correct += (out.argmax(dim=1) == y).sum().item()
        count += y.numel()
    return total / len(loader), correct / count

def training_loop(model: nn.Module, loss_fn, optimizer: torch.optim.Optimizer, n_epochs: int,
                  train_loader: torch.utils.data.DataLoader,
                  val_loader: torch.utils.data.DataLoader, device:str="cpu",
                  plot_path:Optional[str]=None, show_plot:bool=False, save_path:Optional[str]= None):

    model.to(device)
    if save_path:
        Path(save_path).mkdir(parents=True, exist_ok=True)
    best_vloss = float("inf")
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    try:
        for epoch in range(n_epochs):
            loss, acc = train_one_epoch(model, loss_fn, optimizer, train_loader, device,
                                        desc=f"train {epoch + 1}/{n_epochs}")
            vloss, vacc = eval_model(model, loss_fn, val_loader, device, desc=f"val   {epoch + 1}/{n_epochs}")
            train_losses.append(loss)
            val_losses.append(vloss)
            train_accs.append(acc)
            val_accs.append(vacc)
            print(f"epoch {epoch + 1}/{n_epochs}  train={loss:.4f}  val={vloss:.4f}  "
                  f"acc_train={acc:.2%}  acc_val={vacc:.2%}")
            if save_path:
                if vloss < best_vloss:
                    best_vloss = vloss
                    torch.save(model.state_dict(), Path(save_path) / "best_epoch.pt")
                torch.save(model.state_dict(), Path(save_path) / "last_epoch.pt")
    except KeyboardInterrupt:
        print(f"\nEntraînement interrompu après {len(train_losses)} epoch(s)")
    finally:
        if train_losses:
            plot_loss(train_losses, val_losses, save_path=plot_path, show=show_plot)
            if plot_path:
                plot_accuracy(train_accs, val_accs, save_path=str(Path(plot_path).with_name("accuracy.png")),
                              show=show_plot)
    return {"train_loss": train_losses, "val_loss": val_losses, "train_acc": train_accs, "val_acc": val_accs}
