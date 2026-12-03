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

    imu     : IMU of frames t-window+1 .. t       -> (window, 6)
    ctrl    : controls of frames t-window .. t-1  -> (window, 4)   (shifted by one so the
              current action is never an input, otherwise move_stop leaks through throttle)
    rgb     : (optional) image features of the last img_k frames up to t -> (img_k, 512)
    thermal : (optional) same, for the thermal camera
    y       : [move_stop, steering] at frame t    -> (2,)
    """

    def __init__(self, df, window, stats, feats=None, img_k=4):
        self.window = window
        self.img_k = img_k

        # normalize with the train statistics
        imu = (df[IMU_COLS].to_numpy() - stats["imu_mean"]) / stats["imu_std"]
        ctrl = (df[CTRL_COLS].to_numpy() - stats["ctrl_mean"]) / stats["ctrl_std"]
        self.imu = imu.astype(np.float32)
        self.ctrl = ctrl.astype(np.float32)
        self.y = df[TARGET_COLS].to_numpy(dtype=np.float32)

        # image features (one row per csv row), normalized the same way
        self.feats = {}
        for name, arr in (feats or {}).items():
            self.feats[name] = ((arr - stats[name + "_mean"]) / stats[name + "_std"]).astype(np.float32)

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
        item = {
            "imu": torch.from_numpy(self.imu[t - self.window + 1 : t + 1]),
            "ctrl": torch.from_numpy(self.ctrl[t - self.window : t]),
            "y": torch.from_numpy(self.y[t]),
        }
        for name, f in self.feats.items():
            item[name] = torch.from_numpy(f[t - self.img_k + 1 : t + 1])
        return item

    def targets(self):
        """All targets in dataset order, handy for class weights."""
        return self.y[self.ends]

    def previous_targets(self):
        """Targets of the frame before each sample, used for the persistence baseline."""
        return self.y[np.array(self.ends) - 1]


def get_stats(train_df, train_feats):
    """Mean/std from the train split only."""
    stats = {
        "imu_mean": train_df[IMU_COLS].mean().to_numpy(),
        "imu_std": train_df[IMU_COLS].std().to_numpy() + 1e-6,
        "ctrl_mean": train_df[CTRL_COLS].mean().to_numpy(),
        "ctrl_std": train_df[CTRL_COLS].std().to_numpy() + 1e-6,
    }
    for name, arr in train_feats.items():
        stats[name + "_mean"] = arr.mean(axis=0)
        stats[name + "_std"] = arr.std(axis=0) + 1e-6
    return stats


def get_dataloaders(csv_path="data/IL_ready.csv", window=10, batch_size=64,
                    train_frac=0.70, val_frac=0.15, features=(), img_k=4, verbose=True):
    """
    Splits the recording in time order (train | val | test), so no window can touch two splits.
    features: names of image features to load, e.g. ("rgb", "thermal"),
              from data/<name>_features.npy (one row per row of the csv).
    Returns train/val/test loaders and the normalization stats.
    """
    df = pd.read_csv(csv_path)
    df["row"] = np.arange(len(df))                       # original csv row, to find the features
    df = df.sort_values("time").reset_index(drop=True)

    all_feats = {name: np.load(f"data/{name}_features.npy")[df["row"].to_numpy()] for name in features}

    n = len(df)
    a = int(n * train_frac)
    b = int(n * (train_frac + val_frac))
    bounds = {"train": (0, a), "val": (a, b), "test": (b, n)}

    def part(name):
        lo, hi = bounds[name]
        return df[lo:hi].reset_index(drop=True), {k: v[lo:hi] for k, v in all_feats.items()}

    train_df, train_feats = part("train")
    stats = get_stats(train_df, train_feats)

    datasets = {}
    for name in bounds:
        part_df, part_feats = (train_df, train_feats) if name == "train" else part(name)
        datasets[name] = ILDataset(part_df, window, stats, part_feats, img_k)

        # every split needs both classes, otherwise PR-AUC / F1 mean nothing
        moves = int((datasets[name].targets()[:, 0] == 1).sum())
        stops = len(datasets[name]) - moves
        if verbose:
            print(f"{name}: {len(datasets[name])} windows | move {moves} | stop {stops}")
        assert moves > 0 and stops > 0, f"{name} split is missing a class"

    train_loader = DataLoader(datasets["train"], batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(datasets["val"], batch_size=batch_size)
    test_loader = DataLoader(datasets["test"], batch_size=batch_size)
    return train_loader, val_loader, test_loader, stats


if __name__ == "__main__":
    train_loader, val_loader, test_loader, stats = get_dataloaders()
    batch = next(iter(train_loader))
    print({k: tuple(v.shape) for k, v in batch.items()})
