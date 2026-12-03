import copy
import random

import numpy as np
import torch
import torch.nn.functional as F

from src.dataset import get_dataloaders
from src.metrics import score_predictions
from src.model import Model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_loss(stop_logit, steer, y, pos_weight):
    """
    stop  : BCE with logits. stop = 1 - move_stop, and stops are rare so they get pos_weight.
    steer : Huber, only on frames where the vehicle is moving (steering means nothing when stopped).
    """
    move, steer_true = y[:, 0], y[:, 1]
    stop_loss = F.binary_cross_entropy_with_logits(stop_logit, 1 - move, pos_weight=pos_weight)

    per_sample = F.smooth_l1_loss(steer, steer_true, reduction="none")
    steer_loss = (per_sample * move).sum() / move.sum().clamp(min=1)
    return stop_loss + steer_loss


@torch.no_grad()
def predict(model, loader):
    """Returns stop probability and steering for every sample, in dataset order."""
    model.eval()
    stop_prob, steer = [], []
    for batch in loader:
        stop_logit, s = model(batch)
        stop_prob.append(torch.sigmoid(stop_logit))
        steer.append(s)
    return torch.cat(stop_prob).numpy(), torch.cat(steer).numpy()


def val_loss(model, loader, pos_weight):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            stop_logit, steer = model(batch)
            total += compute_loss(stop_logit, steer, batch["y"], pos_weight).item() * len(batch["y"])
            n += len(batch["y"])
    return total / n


def make_pos_weight(train_loader):
    targets = train_loader.dataset.targets()
    stops = (targets[:, 0] == 0).sum()
    moves = (targets[:, 0] == 1).sum()
    return torch.tensor(moves / stops, dtype=torch.float32)     # ~13 when only 7% are stops


def overfit_one_batch(branches=("imu", "ctrl"), steps=300, seed=0):
    """Sanity check: the model must be able to memorize one small batch. If not, there is a bug."""
    set_seed(seed)
    features = [b for b in branches if b in ("rgb", "thermal")]
    train_loader, _, _, _ = get_dataloaders(features=features, batch_size=32, verbose=False)
    batch = next(iter(train_loader))
    pos_weight = make_pos_weight(train_loader)

    # no dropout here, we only want to see if it can memorize
    model = Model(branches, dropout=0.0, branch_dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    model.train()
    for step in range(steps):
        stop_logit, steer = model(batch)
        loss = compute_loss(stop_logit, steer, batch["y"], pos_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"  step {step:3d}  loss {loss.item():.4f}")
    return loss.item()


def train(branches=("imu", "ctrl"), seed=0, epochs=80, patience=10, lr=1e-3, weight_decay=1e-4,
          window=10, verbose=True):
    """Trains with early stopping on val loss. Returns the best model and its loaders."""
    set_seed(seed)
    features = [b for b in branches if b in ("rgb", "thermal")]
    train_loader, val_loader, test_loader, _ = get_dataloaders(window=window, features=features, verbose=False)
    pos_weight = make_pos_weight(train_loader)

    model = Model(branches)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            stop_logit, steer = model(batch)
            loss = compute_loss(stop_logit, steer, batch["y"], pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()

        v = val_loss(model, val_loader, pos_weight)
        if verbose:
            print(f"epoch {epoch:2d}  val loss {v:.4f}")

        if v < best_loss:
            best_loss, best_state, bad_epochs = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print("early stopping")
                break

    model.load_state_dict(best_state)
    return model, val_loader, test_loader


def score_model(model, loader):
    stop_prob, steer = predict(model, loader)
    y = loader.dataset.targets()
    return score_predictions(y[:, 0].astype(int), stop_prob, y[:, 1], steer)


if __name__ == "__main__":
    print("Overfit one batch (loss should go close to 0):")
    overfit_one_batch()

    print("\nTraining IMU + controls:")
    model, val_loader, test_loader = train(("imu", "ctrl"))
    print("val ", score_model(model, val_loader))
    print("test", score_model(model, test_loader))
