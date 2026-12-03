import copy
import random

import numpy as np
import torch
import torch.nn.functional as F

from src.dataset import get_dataloaders
from src.metrics import f1_score
from src.model import Model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def steer_scale(train_loader):
    """Std of the steering while moving (about 0.05). The steering target is divided by it."""
    move, steer = train_loader.dataset.future()
    return float(steer[move == 1].std())


def make_pos_weight(train_loader):
    """Stops are rare, so a missed stop costs more: weight = moves / stops."""
    move, _ = train_loader.dataset.future()
    return torch.tensor((move == 1).sum() / max((move == 0).sum(), 1), dtype=torch.float32)


def compute_loss(stop_logit, steer_scaled, move, steer, pos_weight, steer_std):
    """
    All tensors are (batch, horizon): one number per future step.
    stop  : BCE with logits (stop = 1 - move), stops weighted by pos_weight.
    steer : L1 on steering / std, only on steps where the vehicle is moving
            (steering means nothing while stopped).
    """
    stop_loss = F.binary_cross_entropy_with_logits(stop_logit, 1 - move, pos_weight=pos_weight)
    per_step = (steer_scaled - steer / steer_std).abs()
    steer_loss = (per_step * move).sum() / move.sum().clamp(min=1)
    return stop_loss + steer_loss


def batch_loss(model, batch, pos_weight, steer_std):
    stop_logit, steer_scaled = model(batch["imu"], batch["state"])
    return compute_loss(stop_logit, steer_scaled, batch["move"], batch["steer"], pos_weight, steer_std)


@torch.no_grad()
def predict(model, loader, steer_std):
    """Stop probability and steering (real units, clipped to [-1, 1]), both (N, horizon), in dataset order."""
    model.eval()
    stop_prob, steer = [], []
    for batch in loader:
        stop_logit, steer_scaled = model(batch["imu"], batch["state"])
        stop_prob.append(torch.sigmoid(stop_logit))
        steer.append((steer_scaled * steer_std).clamp(-1, 1))
    return torch.cat(stop_prob).numpy(), torch.cat(steer).numpy()


@torch.no_grad()
def eval_loss(model, loader, pos_weight, steer_std):
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        total += batch_loss(model, batch, pos_weight, steer_std).item() * len(batch["imu"])
        n += len(batch["imu"])
    return total / n


def train(seed=0, horizon=5, epochs=40, patience=6, lr=1e-3, weight_decay=1e-4):
    """Trains with early stopping on the validation loss. Returns the best model and what evaluate.py needs."""
    set_seed(seed)
    train_loader, val_loader, test_loader, _ = get_dataloaders(horizon=horizon, verbose=False)
    steer_std = steer_scale(train_loader)
    pos_weight = make_pos_weight(train_loader)

    model = Model(horizon)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            loss = batch_loss(model, batch, pos_weight, steer_std)
            opt.zero_grad()
            loss.backward()
            opt.step()

        v = eval_loss(model, val_loader, pos_weight, steer_std)
        if v < best_loss:
            best_loss, best_state, bad_epochs = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return model, steer_std, train_loader, val_loader, test_loader


def tune_threshold(stop_prob, stop_true):
    """Stop threshold with the best F1 on the validation set. Falls back to 0.5 if a class is missing."""
    if stop_true.sum() == 0 or stop_true.sum() == stop_true.size:
        return 0.5
    grid = np.arange(0.05, 0.96, 0.05)
    scores = [f1_score(stop_true.ravel(), (stop_prob >= t).astype(int).ravel()) for t in grid]
    return float(grid[int(np.argmax(scores))])


def overfit_one_batch(steps=300, seed=0):
    """Sanity check: the model must be able to memorize one small batch. If not, there is a bug."""
    set_seed(seed)
    train_loader, _, _, _ = get_dataloaders(batch_size=32, verbose=False)
    batch = next(iter(train_loader))
    steer_std = steer_scale(train_loader)
    pos_weight = make_pos_weight(train_loader)

    model = Model(dropout=0.0)                      # no dropout: we only want to see it memorize
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for step in range(steps):
        loss = batch_loss(model, batch, pos_weight, steer_std)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            print(f"  step {step:3d}  loss {loss.item():.4f}")


if __name__ == "__main__":
    print("Overfit one batch (the loss should go close to 0):")
    overfit_one_batch()
