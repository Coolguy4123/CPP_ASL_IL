import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.dataset import get_dataloaders
from src.model import MultiTaskTCN

STEER_WEIGHT = 0.5   # keeps steering from dominating the total loss


def focal_loss(logits, y, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p_t = torch.exp(-bce)
    return ((1 - p_t) ** gamma * bce).mean()


def make_move_stop_loss(move_stop):
    """
    Picks the move_stop loss from the TRAIN class balance.
    stop < 10% -> BCE with stop samples weighted n_move / n_stop
    one class > 95% -> focal loss
    """
    n_stop = int((move_stop == 0).sum())
    n_move = int((move_stop == 1).sum())
    frac_stop = n_stop / len(move_stop)
    print(f"train move_stop balance: {n_move} move, {n_stop} stop ({frac_stop:.1%} stop)")

    if max(frac_stop, 1 - frac_stop) > 0.95:
        print("-> focal loss")
        return focal_loss
    if frac_stop < 0.10:
        # pos_weight in BCEWithLogits would scale the move class (=1), the majority,
        # so the minority stop samples are weighted directly instead
        stop_weight = n_move / n_stop
        print(f"-> weighted BCE, stop weight {stop_weight:.2f}")
        return lambda logits, y: F.binary_cross_entropy_with_logits(
            logits, y, weight=torch.where(y == 0, stop_weight, 1.0))
    print("-> plain BCE")
    return F.binary_cross_entropy_with_logits


def run_epoch(model, loader, move_stop_loss, optimizer=None):
    """One pass over loader; trains if an optimizer is given. Returns mean loss components."""
    model.train(optimizer is not None)
    sums = {"bce": 0.0, "huber": 0.0, "mse_future": 0.0, "total": 0.0}
    n = 0
    with torch.set_grad_enabled(optimizer is not None):
        for imu, ctrl, y_action, y_future in loader:
            action_out, future_out = model(imu, ctrl)
            bce = move_stop_loss(action_out[:, 0], y_action[:, 0])
            huber = F.smooth_l1_loss(action_out[:, 1], y_action[:, 1], beta=0.1)
            mse_future = F.mse_loss(future_out, y_future)
            total = bce + STEER_WEIGHT * huber + mse_future

            if optimizer is not None:
                optimizer.zero_grad()
                total.backward()
                optimizer.step()

            b = len(imu)
            n += b
            for k, v in [("bce", bce), ("huber", huber), ("mse_future", mse_future), ("total", total)]:
                sums[k] += v.item() * b
    return {k: v / n for k, v in sums.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/IL_ready.csv")
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="checkpoints/best.pt")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_loader, val_loader, _, stats = get_dataloaders(args.csv, window=args.window)
    y_action, _ = train_loader.dataset.targets()
    move_stop_loss = make_move_stop_loss(y_action[:, 0])

    config = {"hidden": 64, "kernel_size": 3, "dilations": [1, 2, 4, 8], "dropout": 0.1}
    model = MultiTaskTCN(**config)
    assert model.receptive_field >= args.window, "add a dilation, receptive field < window"
    print(f"receptive field {model.receptive_field}, window {args.window}, "
          f"{sum(p.numel() for p in model.parameters())} params")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    best, bad_epochs = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, move_stop_loss, optimizer)
        va = run_epoch(model, val_loader, move_stop_loss)
        scheduler.step(va["total"])

        fmt = lambda d: " ".join(f"{k} {v:.4f}" for k, v in d.items())
        print(f"epoch {epoch:3d} | train {fmt(tr)} | val {fmt(va)}")

        if va["total"] < best:
            best, bad_epochs = va["total"], 0
            torch.save({
                "model": model.state_dict(),
                "config": config,
                "window": args.window,
                "stats": {k: np.asarray(v).tolist() for k, v in stats.items()},
                "epoch": epoch,
                "val_loss": best,
            }, args.out)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stop at epoch {epoch}")
                break

    print(f"best val loss {best:.4f}, saved {args.out}")


if __name__ == "__main__":
    main()
