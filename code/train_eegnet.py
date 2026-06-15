from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_ssvep import DATA_ROOT, SUBJECTS, SAMPLE_RATE, build_datasets
from model_eegnet import EEGNet, count_parameters


RESULTS_DIR = Path("/spaces/bci/results")
MODEL_DIR = Path("/spaces/bci/results/eegnet_models")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = torch.argmax(logits, dim=1)
    return float((pred == y).float().mean().item())


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_n = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()

        batch_n = int(y.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_n
        total_correct += int((torch.argmax(logits, dim=1) == y).sum().detach().cpu())
        total_n += batch_n

    return total_loss / total_n, total_correct / total_n


def train_one_window(
    window: float,
    subjects: list[int],
    data_root: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    dropout: float,
    seed: int,
    num_workers: int,
    save_model: bool,
    weight_decay: float = 0.0,
    label_smoothing: float = 0.0,
    lr_scheduler: str = "none",
    lr_factor: float = 0.5,
    lr_patience: int = 8,
    model_prefix: str = "eegnet",
) -> tuple[dict[str, float], pd.DataFrame]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_samples = int(window * SAMPLE_RATE)

    train_ds, val_ds, test_ds = build_datasets(window, subjects=subjects, data_root=data_root)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())

    model = EEGNet(n_channels=9, n_classes=40, n_samples=n_samples, dropout=dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = None
    if lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=lr_factor,
            patience=lr_patience,
        )
    elif lr_scheduler != "none":
        raise ValueError(f"Unsupported lr_scheduler: {lr_scheduler}")

    best_val_acc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    history: list[dict[str, float]] = []

    progress = tqdm(range(1, epochs + 1), desc=f"EEGNet {window:g}s", leave=False)
    for epoch in progress:
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        history.append(
            {
                "window": window,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        if scheduler is not None:
            scheduler.step(val_loss)
        progress.set_postfix(
            train_acc=f"{train_acc:.3f}",
            val_acc=f"{val_acc:.3f}",
            lr=f"{optimizer.param_groups[0]['lr']:.1e}",
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    train_loss, train_acc = run_epoch(model, train_loader, criterion, device)
    val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
    test_loss, test_acc = run_epoch(model, test_loader, criterion, device)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if save_model:
        model_path = MODEL_DIR / f"{model_prefix}_{window:g}s.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "window": window,
                "subjects": subjects,
                "n_samples": n_samples,
                "params": count_parameters(model),
                "weight_decay": weight_decay,
                "label_smoothing": label_smoothing,
                "lr_scheduler": lr_scheduler,
            },
            model_path,
        )

    result = {
        "window": window,
        "n_subjects": len(subjects),
        "train_trials": len(train_ds),
        "val_trials": len(val_ds),
        "test_trials": len(test_ds),
        "best_epoch": best_epoch,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "parameters": count_parameters(model),
        "device": str(device),
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "lr_scheduler": lr_scheduler,
        "lr_factor": lr_factor,
        "lr_patience": lr_patience,
    }
    return result, pd.DataFrame(history)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EEGNet on the SSVEP benchmark")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--windows", type=float, nargs="+", default=[5.0])
    parser.add_argument("--subjects", type=int, nargs="+", default=SUBJECTS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--lr-scheduler", choices=["none", "plateau"], default="none")
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--lr-patience", type=int, default=8)
    parser.add_argument("--output-prefix", type=str, default="eegnet")
    parser.add_argument("--save-model", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_results: list[dict[str, float]] = []
    all_history: list[pd.DataFrame] = []

    for window in args.windows:
        result, history = train_one_window(
            window=window,
            subjects=list(args.subjects),
            data_root=args.data_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            dropout=args.dropout,
            seed=args.seed,
            num_workers=args.num_workers,
            save_model=args.save_model,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            lr_scheduler=args.lr_scheduler,
            lr_factor=args.lr_factor,
            lr_patience=args.lr_patience,
            model_prefix=args.output_prefix,
        )
        all_results.append(result)
        all_history.append(history)
        print(
            f"window={window:g}s "
            f"train_acc={result['train_acc']:.6f} "
            f"val_acc={result['val_acc']:.6f} "
            f"test_acc={result['test_acc']:.6f} "
            f"best_epoch={int(result['best_epoch'])}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(all_results)
    history = pd.concat(all_history, ignore_index=True)
    results_path = RESULTS_DIR / f"{args.output_prefix}_results.csv"
    history_path = RESULTS_DIR / f"{args.output_prefix}_history.csv"
    results.to_csv(results_path, index=False)
    history.to_csv(history_path, index=False)
    print(f"Saved: {results_path}")
    print(f"Saved: {history_path}")


if __name__ == "__main__":
    main()
