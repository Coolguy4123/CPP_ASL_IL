import torch
import torch.nn as nn
from pytorch_tcn import TCN

# number of input channels of each branch
BRANCH_IN = {"imu": 6, "ctrl": 4, "rgb": 512, "thermal": 512}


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
    """One encoder per branch -> concat -> MLP -> stop logit + steering in [-1, 1]."""

    def __init__(self, branches=("imu", "ctrl"), hidden=32, emb=64, dropout=0.2, branch_dropout=0.1):
        super().__init__()
        self.branches = list(branches)
        self.branch_dropout = branch_dropout

        self.enc = nn.ModuleDict({b: Encoder(BRANCH_IN[b], hidden, emb, dropout) for b in self.branches})
        self.mlp = nn.Sequential(
            nn.Linear(emb * len(self.branches), 64),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.stop_head = nn.Linear(64, 1)
        self.steer_head = nn.Linear(64, 1)

    def forward(self, batch):
        vecs = []
        for b in self.branches:
            v = self.enc[b](batch[b])
            # modality dropout: sometimes hide a whole branch so the model can't rely on just one
            if self.training and len(self.branches) > 1 and self.branch_dropout > 0:
                keep = (torch.rand(v.size(0), 1, device=v.device) > self.branch_dropout).float()
                v = v * keep
            vecs.append(v)

        h = self.mlp(torch.cat(vecs, dim=1))
        stop_logit = self.stop_head(h).squeeze(-1)           # raw logit, 1 = stop
        steer = torch.tanh(self.steer_head(h)).squeeze(-1)   # [-1, 1]
        return stop_logit, steer
