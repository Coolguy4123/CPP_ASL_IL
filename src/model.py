import torch
import torch.nn as nn


class CausalConv1d(nn.Conv1d):
    """Conv1d with left padding only, so output at time t sees inputs <= t."""

    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__(in_ch, out_ch, kernel_size, dilation=dilation)
        self.left_pad = (kernel_size - 1) * dilation

    def forward(self, x):
        return super().forward(nn.functional.pad(x, (self.left_pad, 0)))


class TemporalBlock(nn.Module):
    """Residual block from Bai et al. 2018: two dilated causal convs + skip connection."""

    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(in_ch, out_ch, kernel_size, dilation), nn.ReLU(), nn.Dropout(dropout),
            CausalConv1d(out_ch, out_ch, kernel_size, dilation), nn.ReLU(), nn.Dropout(dropout),
        )
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.net(x) + self.skip(x))


def receptive_field(kernel_size, dilations):
    # two convs per block
    return 1 + 2 * (kernel_size - 1) * sum(dilations)


class MultiTaskTCN(nn.Module):
    """
    Shared causal TCN backbone with two heads.

    imu (B, window, 6) + ctrl (B, window, 2) -> (B, window, 8), window is the time axis.
    action head -> (B, 2): [move_stop logit, steering]
    future head -> (B, 2): [future_speed, future_heading_change]
    """

    def __init__(self, in_ch=8, hidden=64, kernel_size=3, dilations=(1, 2, 4, 8), dropout=0.1):
        super().__init__()
        blocks, ch = [], in_ch
        for d in dilations:
            blocks.append(TemporalBlock(ch, hidden, kernel_size, d, dropout))
            ch = hidden
        self.backbone = nn.Sequential(*blocks)
        self.receptive_field = receptive_field(kernel_size, dilations)

        self.action_head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 2))
        self.future_head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, imu, ctrl):
        x = torch.cat([imu, ctrl], dim=2)      # (B, T, 8)
        x = x.transpose(1, 2)                  # Conv1d wants (B, C, T); time stays the conv axis
        h = self.backbone(x)[:, :, -1]         # features of the last timestep -> (B, hidden)
        return self.action_head(h), self.future_head(h)
