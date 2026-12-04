import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from src.features import HORIZON

IMU_COLS = [
    "linear_acceleration_x_filtered", "linear_acceleration_y_filtered", "linear_acceleration_z_filtered",
    "angular_velocity_x_filtered", "angular_velocity_y_filtered", "angular_velocity_z_filtered",
]
# device data only: steering and throttle are human controls, never inputs
CTRL_COLS = ["speed_mps", "yaw_rate_rps"]
ACTION_COLS = ["move_stop", "steering"]
FUTURE_COLS = ["future_speed", "future_heading_change"]


class ILDataset(Dataset):
    """
    One sample = a window of the last `window` frames, ending at frame t.

    imu      : IMU of frames t-window+1 .. t            -> (window, 6)
    ctrl     : speed/yaw rate of frames t-window .. t-1 -> (window, 2)   (shifted by one,
               so frame t only reaches the model through the IMU, same as before)
    y_action : [move_stop, steering] at frame t          -> (2,)   steering normalized
    y_future : [future_speed, future_heading_change]     -> (2,)   normalized
    """

    def __init__(self, df, window, stats, horizon=HORIZON):
        self.window = window

        # normalize with the train statistics
        imu = (df[IMU_COLS].to_numpy() - stats["imu_mean"]) / stats["imu_std"]
        ctrl = (df[CTRL_COLS].to_numpy() - stats["ctrl_mean"]) / stats["ctrl_std"]
        self.imu = imu.astype(np.float32)
        self.ctrl = ctrl.astype(np.float32)

        y_action = df[ACTION_COLS].to_numpy(dtype=np.float64)
        y_action[:, 1] = (y_action[:, 1] - stats["steer_mean"]) / stats["steer_std"]
        self.y_action = y_action.astype(np.float32)
        y_future = (df[FUTURE_COLS].to_numpy() - stats["future_mean"]) / stats["future_std"]
        self.y_future = y_future.astype(np.float32)

        # raw values for the persistence baseline (original units)
        self.steering_raw = df["steering"].to_numpy(dtype=np.float32)
        self.speed_raw = df["speed_mps"].to_numpy(dtype=np.float32)

        # a window needs window+1 rows (ctrl history reaches one frame further back),
        # all in the same block, and frame t+horizon must exist in the same block too,
        # so the future targets never span a time gap or run into the next split
        block = df["block_id"].to_numpy()
        future_ok = ~np.isnan(self.y_future).any(axis=1)
        self.ends = [
            t for t in range(window, len(df) - horizon)
            if block[t - window] == block[t] == block[t + horizon] and future_ok[t]
        ]

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i):
        t = self.ends[i]
        imu = self.imu[t - self.window + 1 : t + 1]
        ctrl = self.ctrl[t - self.window : t]
        return (torch.from_numpy(imu), torch.from_numpy(ctrl),
                torch.from_numpy(self.y_action[t]), torch.from_numpy(self.y_future[t]))

    def targets(self):
        """All (normalized) targets in dataset order, handy for class weights."""
        return self.y_action[self.ends], self.y_future[self.ends]

    def persistence(self):
        """Last known steering (frame t-1) and current speed (frame t), original units."""
        ends = np.array(self.ends)
        return self.steering_raw[ends - 1], self.speed_raw[ends]


def get_stats(train_df):
    """Mean/std from the train split only."""
    future = train_df[FUTURE_COLS].dropna()
    return {
        "imu_mean": train_df[IMU_COLS].mean().to_numpy(),
        "imu_std": train_df[IMU_COLS].std().to_numpy() + 1e-6,
        "ctrl_mean": train_df[CTRL_COLS].mean().to_numpy(),
        "ctrl_std": train_df[CTRL_COLS].std().to_numpy() + 1e-6,
        "steer_mean": float(train_df["steering"].mean()),
        "steer_std": float(train_df["steering"].std()) + 1e-6,
        "future_mean": future.mean().to_numpy(),
        "future_std": future.std().to_numpy() + 1e-6,
    }


def get_dataloaders(csv_path="data/IL_ready.csv", window=10, batch_size=64,
                    train_frac=0.70, val_frac=0.15, horizon=HORIZON):
    """
    Splits the recording in time order (train | val | test), so no window can touch two splits.
    Returns train/val/test loaders and the normalization stats.
    """
    df = pd.read_csv(csv_path).sort_values("time").reset_index(drop=True)

    n = len(df)
    a = int(n * train_frac)
    b = int(n * (train_frac + val_frac))
    train_df, val_df, test_df = df[:a], df[a:b].reset_index(drop=True), df[b:].reset_index(drop=True)

    stats = get_stats(train_df)
    train_ds = ILDataset(train_df, window, stats, horizon)
    val_ds = ILDataset(val_df, window, stats, horizon)
    test_ds = ILDataset(test_df, window, stats, horizon)

    for name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        stops = int((ds.targets()[0][:, 0] == 0).sum())
        print(f"{name}: {len(ds)} windows, {stops} stop")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)
    return train_loader, val_loader, test_loader, stats


if __name__ == "__main__":
    train_loader, val_loader, test_loader, stats = get_dataloaders()
    imu, ctrl, y_action, y_future = next(iter(train_loader))
    print("imu", imu.shape, "ctrl", ctrl.shape, "y_action", y_action.shape, "y_future", y_future.shape)
