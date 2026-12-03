"""Quick checks for the model. Run: python test_model.py"""
import torch
from src.model import Encoder, Model


def test_encoder_is_causal():
    # change only the LAST time step; earlier steps must not see it.
    # The encoder returns the last step only, so test the inner TCN directly.
    enc = Encoder(num_in=6).eval()
    x = torch.randn(4, 10, 6)
    x_changed = x.clone()
    x_changed[:, -1] += 5.0

    with torch.no_grad():
        a = enc.tcn(x)
        b = enc.tcn(x_changed)

    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6), "future step leaked into the past"
    assert not torch.allclose(a[:, -1], b[:, -1]), "last step should change"


def test_output_shapes():
    imu, state = torch.randn(8, 10, 6), torch.randn(8, 10, 2)
    stop_logit, steer = Model(horizon=5)(imu, state)
    assert stop_logit.shape == (8, 5) and steer.shape == (8, 5)      # 5 stop numbers + 5 steering numbers


def test_act_is_binary():
    imu, state = torch.randn(32, 10, 6), torch.randn(32, 10, 2)
    model = Model(horizon=5)
    move_stop, steering = model.act(imu, state, threshold=0.5, steer_std=0.05)
    assert move_stop.shape == (32, 5) and set(move_stop.flatten().tolist()) <= {0, 1}
    assert steering.abs().max() <= 1
    assert model.act(imu, state, threshold=0.0)[0].sum() == 0              # threshold 0: always stop
    assert model.act(imu, state, threshold=1.1)[0].sum() == 32 * 5         # threshold > 1: never stop


if __name__ == "__main__":
    test_encoder_is_causal()
    test_output_shapes()
    test_act_is_binary()
    print("all model tests passed")
