import torch

from app.services.anomaly import greedy_coreset


def test_greedy_coreset_picks_spread_points():
    torch.manual_seed(0)
    a = torch.randn(200, 16) * 0.01
    b = torch.randn(200, 16) * 0.01 + 5.0
    core = greedy_coreset(torch.cat([a, b]), ratio=0.01, proj_dim=8)
    assert core.shape == (4, 16)
    # both clusters must be represented in the coreset
    assert (core.mean(1) < 2.5).any() and (core.mean(1) > 2.5).any()
