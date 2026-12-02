import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

IMU_COLS = [
    "linear_acceleration_x_filtered", "linear_acceleration_y_filtered", "linear_acceleration_z_filtered",
    "angular_velocity_x_filtered", "angular_velocity_y_filtered", "angular_velocity_z_filtered",
]
CTRL_COLS = ["steering", "throttle", "speed_mps", "yaw_rate_rps"]
TARGET_COLS = ["move_stop", "steering"]


class ILDataset(Dataset):
    """
    One sample = a window of the last `window` frames, ending at frame t.

    imu  : IMU of frames t-window+1 .. t       -> (window, 6)
    ctrl : controls of frames t-window .. t-1  -> (window, 4)   (shifted by one so the
           current action is never an input, otherwise move_stop leaks through throttle)
    y    : [move_stop, steering] at frame t    -> (2,)
    """

    def __init__(self, df, window, stats):
        self.window = window

        # normalize with the train statistics
        imu = (df[IMU_COLS].to_numpy() - stats["imu_mean"]) / stats["imu_std"]
        ctrl = (df[CTRL_COLS].to_numpy() - stats["ctrl_mean"]) / stats["ctrl_std"]
        self.imu = imu.astype(np.float32)
        self.ctrl = ctrl.astype(np.float32)
        self.y = df[TARGET_COLS].to_numpy(dtype=np.float32)

        # a window needs window+1 rows (ctrl history reaches one frame further back)
        # and all of them must be in the same block (no time gap inside)
        block = df["block_id"].to_numpy()
        self.ends = [
            t for t in range(window, len(df))
            if block[t - window] == block[t]
        ]

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i):
        t = self.ends[i]
        imu = self.imu[t - self.window + 1 : t + 1]
        ctrl = self.ctrl[t - self.window : t]
        y = self.y[t]
        return torch.from_numpy(imu), torch.from_numpy(ctrl), torch.from_numpy(y)

    def targets(self):
        """All targets in dataset order, handy for class weights."""
        return self.y[self.ends]


def get_stats(train_df):
    """Mean/std from the train split only."""
    return {
        "imu_mean": train_df[IMU_COLS].mean().to_numpy(),
        "imu_std": train_df[IMU_COLS].std().to_numpy() + 1e-6,
        "ctrl_mean": train_df[CTRL_COLS].mean().to_numpy(),
        "ctrl_std": train_df[CTRL_COLS].std().to_numpy() + 1e-6,
    }


def get_dataloaders(csv_path="data/IL_ready.csv", window=10, batch_size=64,
                    train_frac=0.70, val_frac=0.15):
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
    train_ds = ILDataset(train_df, window, stats)
    val_ds = ILDataset(val_df, window, stats)
    test_ds = ILDataset(test_df, window, stats)

    for name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        stops = int((ds.targets()[:, 0] == 0).sum())
        print(f"{name}: {len(ds)} windows, {stops} stop")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)
    return train_loader, val_loader, test_loader, stats


if __name__ == "__main__":
    train_loader, val_loader, test_loader, stats = get_dataloaders()
    imu, ctrl, y = next(iter(train_loader))
    print("imu", imu.shape, "ctrl", ctrl.shape, "y", y.shape)
