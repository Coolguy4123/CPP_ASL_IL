import torch
import torch.nn as nn
from pytorch_tcn import TCN


class Encoder(nn.Module):
    """Causal TCN over (B, T, channels). Returns one vector from the last time step."""

    def __init__(self, num_in, hidden=32, out_dim=64, dropout=0.2):
        super().__init__()
        self.tcn = TCN(
            num_inputs=num_in,
            num_channels=[hidden] * 3,      # 3 blocks, dilations 1, 2, 4
            kernel_size=3,
            dropout=dropout,
            causal=True,                    # left padding only, no future steps
            activation="relu",
            input_shape="NLC",              # (batch, time, channels)
        )
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, x):                   # (B, T, num_in)
        x = self.tcn(x)                     # (B, T, hidden)
        return self.out(x[:, -1])           # (B, out_dim)


class Model(nn.Module):
    """
    IMU -> TCN  \\
                 concat -> MLP -> stop   (horizon numbers)
    state -> TCN /              -> steer  (horizon numbers)

    stop is a logit (1 = stop). steer is in units of the steering std, because the steering
    target is divided by its std in training: multiply by the std and clip to [-1, 1] to use it.
    """

    def __init__(self, horizon=5, hidden=32, emb=64, dropout=0.2):
        super().__init__()
        self.imu_enc = Encoder(6, hidden, emb, dropout)
        self.state_enc = Encoder(2, hidden, emb, dropout)
        self.mlp = nn.Sequential(
            nn.Linear(2 * emb, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.stop_head = nn.Linear(64, horizon)
        self.steer_head = nn.Linear(64, horizon)

    def forward(self, imu, state):
        h = self.mlp(torch.cat([self.imu_enc(imu), self.state_enc(state)], dim=1))
        return self.stop_head(h), self.steer_head(h)

    @torch.no_grad()
    def act(self, imu, state, threshold=0.5, steer_std=1.0):
        """
        The hard plan for the next steps, no probabilities.
          move_stop : (B, horizon) of 0 or 1   (1 = move, 0 = stop when P(stop) >= threshold)
          steering  : (B, horizon) in [-1, 1]  (not used on a step where the plan says stop)
        """
        self.eval()
        stop_logit, steer_scaled = self(imu, state)
        move_stop = (torch.sigmoid(stop_logit) < threshold).long()
        steering = (steer_scaled * steer_std).clamp(-1, 1)
        return move_stop, steering
