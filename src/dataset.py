import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

IMU_COLS = [
    "linear_acceleration_x_filtered", "linear_acceleration_y_filtered", "linear_acceleration_z_filtered",
    "angular_velocity_x_filtered", "angular_velocity_y_filtered", "angular_velocity_z_filtered",
]
STATE_COLS = ["speed_mps", "yaw_rate_rps"]     # what the vehicle measures about itself

# stop runs we do not trust as decisions (controller glitches, lost connections), see data/stop_reasons_draft.csv
IGNORE_REASONS = ("random_or_disconnect", "glitch", "uncertain_human")


class ILDataset(Dataset):
    """
    One sample, at time t:

    input
      imu   : the IMU of frames t-window+1 .. t               -> (window, 6)
      state : measured speed and yaw rate of frames t-window .. t-1   -> (window, 2)
              (one frame older than the IMU on purpose, so the speed of "now" cannot give the answer away)
              The operator's commands are NOT an input: the robot will not have them.

    output (the same question for the next `horizon` frames, 0.2 s apart)
      move  : move_stop at t, t+1, ..., t+horizon-1   (1 = move, 0 = stop)  -> (horizon,)
      steer : steering  at t, t+1, ..., t+horizon-1                         -> (horizon,)

    A sample is skipped if any of its target frames is inside a stop we do not trust (label_ok = False).
    """

    def __init__(self, df, window, horizon, stats):
        self.window = window
        self.horizon = horizon

        # normalize the inputs with the train statistics
        imu = (df[IMU_COLS].to_numpy() - stats["imu_mean"]) / stats["imu_std"]
        state = (df[STATE_COLS].to_numpy() - stats["state_mean"]) / stats["state_std"]
        self.imu = imu.astype(np.float32)
        self.state = state.astype(np.float32)
        self.move = df["move_stop"].to_numpy(dtype=np.float32)
        self.steer = df["steering"].to_numpy(dtype=np.float32)

        # raw (not normalized) values, only for the baselines
        self.speed_raw = df["speed_mps"].to_numpy()
        self.gyro_z_raw = df["angular_velocity_z_filtered"].to_numpy()

        # a sample needs frames t-window .. t+horizon-1, all in the same block (no time gap inside),
        # and all its target frames must be trusted
        block = df["block_id"].to_numpy()
        untrusted = np.r_[0, np.cumsum(~df["label_ok"].to_numpy())]
        self.ends = [
            t for t in range(window, len(df) - horizon + 1)
            if block[t - window] == block[t + horizon - 1] and untrusted[t + horizon] == untrusted[t]
        ]
        self.rows = df["pos"].to_numpy()[self.ends]       # position of each sample in the whole recording

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i):
        t = self.ends[i]
        future = slice(t, t + self.horizon)
        return {
            "imu": torch.from_numpy(self.imu[t - self.window + 1 : t + 1]),
            "state": torch.from_numpy(self.state[t - self.window : t]),
            "move": torch.from_numpy(self.move[future]),
            "steer": torch.from_numpy(self.steer[future]),
        }

    def future(self):
        """True move and steering of every sample, shape (N, horizon). For evaluation."""
        idx = np.array(self.ends)[:, None] + np.arange(self.horizon)
        return self.move[idx], self.steer[idx]

    def previous(self):
        """Move, steering and raw speed of the frame before t. For the baselines."""
        prev = np.array(self.ends) - 1
        return self.move[prev], self.steer[prev], self.speed_raw[prev]

    def current_turn(self):
        """The latest raw gyro z (frame t) of every sample: how the vehicle is turning right now."""
        return self.gyro_z_raw[np.array(self.ends)]


def get_stats(train_df):
    """Mean/std from the train split only."""
    return {
        "imu_mean": train_df[IMU_COLS].mean().to_numpy(),
        "imu_std": train_df[IMU_COLS].std().to_numpy() + 1e-6,
        "state_mean": train_df[STATE_COLS].mean().to_numpy(),
        "state_std": train_df[STATE_COLS].std().to_numpy() + 1e-6,
    }


def load_table(csv_path="data/IL_ready.csv", reasons_path="data/stop_reasons_draft.csv",
               ignore_reasons=IGNORE_REASONS):
    """
    The recording sorted by time, with
      pos      : position in the sorted recording
      row      : row in the csv file (the notebook uses it to find the cached image features)
      label_ok : False on the frames of stop runs we do not trust as decisions
    """
    df = pd.read_csv(csv_path)
    df["row"] = np.arange(len(df))
    df = df.sort_values("time").reset_index(drop=True)
    df["pos"] = np.arange(len(df))

    df["label_ok"] = True
    reasons = pd.read_csv(reasons_path)
    for _, run in reasons[reasons["reason_v2"].isin(ignore_reasons)].iterrows():
        # the reasons file was made on the time-sorted rows: check we point at the same frame
        assert df["image_count"][run.start_frame] == run.image_count, "stop_reasons file does not match the data"
        df.loc[run.start_frame : run.start_frame + run.length - 1, "label_ok"] = False
    return df


def make_loaders(parts, window, horizon, batch_size, verbose, tag=""):
    """parts: {"train": df, "val": df, "test": df}. Statistics come from the train part only."""
    stats = get_stats(parts["train"])
    sets = {name: ILDataset(part, window, horizon, stats) for name, part in parts.items()}
    if verbose:
        for name, ds in sets.items():
            move, _ = ds.future()
            print(f"{tag}{name}: {len(ds)} samples | stop share per step: {np.round(1 - move.mean(0), 3)}")
    return (
        DataLoader(sets["train"], batch_size=batch_size, shuffle=True),
        DataLoader(sets["val"], batch_size=batch_size),
        DataLoader(sets["test"], batch_size=batch_size),
        stats,
    )


def get_dataloaders(window=10, horizon=5, batch_size=64, train_frac=0.70, val_frac=0.15, verbose=True):
    """Simple split in time order (train | val | test), no sample can touch two splits."""
    df = load_table()
    n = len(df)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    parts = {"train": df[:a], "val": df[a:b].reset_index(drop=True), "test": df[b:].reset_index(drop=True)}
    return make_loaders(parts, window, horizon, batch_size, verbose)


def get_fold(fold, n_folds=5, window=10, horizon=5, batch_size=64, val_frac=0.12, verbose=True):
    """
    Blocked time-series cross-validation.
    The recording is cut in n_folds consecutive blocks. Fold k tests on block k and trains on the rest.
    A gap of window+horizon frames is removed on both sides of the test block, so no train sample
    (its inputs or its future targets) touches it. The last val_frac of the remaining frames is the
    validation block (for early stopping only), again with a gap between it and the train frames.
    """
    df = load_table()
    n = len(df)

    edges = np.linspace(0, n, n_folds + 1).astype(int)
    lo, hi = edges[fold], edges[fold + 1]
    gap = window + horizon

    keep = np.ones(n, dtype=bool)
    keep[max(lo - gap, 0) : min(hi + gap, n)] = False
    rows = np.where(keep)[0]
    n_val = int(len(rows) * val_frac)
    val_rows = rows[-n_val:]
    train_rows = rows[: -n_val - gap]
    test_rows = np.arange(max(lo - window, 0), hi)      # starts earlier only to give the first test samples their history

    def subset(r):
        sub = df.iloc[r].copy()
        piece = (sub["pos"].diff() != 1).cumsum()        # a new piece wherever the rows are not consecutive
        sub["block_id"] = sub["block_id"] * 1000 + piece
        return sub.reset_index(drop=True)

    parts = {"train": subset(train_rows), "val": subset(val_rows), "test": subset(test_rows)}
    return make_loaders(parts, window, horizon, batch_size, verbose, tag=f"fold {fold} ")


if __name__ == "__main__":
    for fold in range(5):
        train_loader, _, _, _ = get_fold(fold)
    batch = next(iter(train_loader))
    print({k: tuple(v.shape) for k, v in batch.items()})
