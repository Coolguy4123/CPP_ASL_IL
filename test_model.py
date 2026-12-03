"""Quick checks for the model. Run: python test_model.py"""
import torch
from src.model import Encoder, Model


def test_encoder_shape():
    out = Encoder(num_in=6)(torch.randn(8, 10, 6))
    assert out.shape == (8, 64)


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


def test_model_outputs():
    batch = {"imu": torch.randn(8, 10, 6), "ctrl": torch.randn(8, 10, 4)}
    stop_logit, steer = Model(("imu", "ctrl"))(batch)
    assert stop_logit.shape == (8,) and steer.shape == (8,)
    assert steer.abs().max() <= 1


if __name__ == "__main__":
    test_encoder_shape()
    test_encoder_is_causal()
    test_model_outputs()
    print("all model tests passed")
