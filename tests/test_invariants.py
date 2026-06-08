import numpy as np
import pytest


def test_nsga2_hypervolume_improves_on_zdt1():
    from src.optim import DecisionSpace, NSGA2Config, run_nsga2

    n_var = 5

    def zdt1(x: np.ndarray):
        f1 = float(x[0])
        g = 1.0 + 9.0 * float(np.sum(x[1:])) / (n_var - 1)
        h = 1.0 - np.sqrt(max(f1 / g, 0.0))
        return f1, g * h

    space = DecisionSpace(
        lower=np.zeros(n_var),
        upper=np.ones(n_var),
        integer=tuple([False] * n_var),
        names=tuple(f"x{i}" for i in range(n_var)),
    )
    cfg = NSGA2Config(population=40, generations=30, hv_reference=(1.0, 1.0))
    res = run_nsga2(zdt1, space=space, config=cfg, seed=0, latency_scale=10.0)
    assert res.hv_history[-1] > res.hv_history[0]


def test_decision_space_repair_enforces_tau_order():
    from src.optim import DecisionSpace

    space = DecisionSpace()
    bad = np.array([5.0, 0.2, 60.0, 0.7, 0.3])
    fixed = space.repair(bad)
    assert fixed[3] < fixed[4]


def test_decision_space_snaps_integer_dims():
    from src.optim import DecisionSpace

    space = DecisionSpace()
    fixed = space.repair(np.array([5.7, 0.22, 71.2, 0.36, 0.62]))
    assert fixed[0] == 6.0
    assert fixed[2] == 71.0


def test_knee_picks_elbow_of_l_shape():
    from src.optim.knee import find_knee_point

    latencies = np.linspace(30, 1500, 21)
    mious = 0.85 - 0.20 * np.exp(-latencies / 100.0)
    F = np.column_stack([mious, latencies])
    knee = find_knee_point(F)
    assert 0 < knee < 5


def test_knee_handles_two_point_front():
    from src.optim.knee import find_knee_point

    F = np.array([[0.80, 50.0], [0.85, 500.0]])
    assert find_knee_point(F) in (0, 1)


def test_ewma_converges_to_constant_input():
    pytest.importorskip("torch")
    from src.decision.ewma import EWMABandwidth

    ewma = EWMABandwidth(alpha=0.3, b_max=100.0, init=0.0)
    for _ in range(200):
        ewma.update(50.0)
    assert abs(ewma.value - 0.5) < 1e-3


def test_ewma_alpha_one_tracks_raw_exactly():
    pytest.importorskip("torch")
    from src.decision.ewma import EWMABandwidth

    ewma = EWMABandwidth(alpha=1.0, b_max=100.0, init=0.0)
    ewma.update(30.0)
    assert abs(ewma.value - 0.30) < 1e-9
    ewma.update(80.0)
    assert abs(ewma.value - 0.80) < 1e-9


def test_decision_weights_must_sum_to_one():
    pytest.importorskip("torch")
    from src.decision import DecisionWeights

    with pytest.raises(ValueError):
        DecisionWeights(w_B=0.5, w_C=0.5, w_R=0.5)


def test_decision_thresholds_must_be_ordered():
    pytest.importorskip("torch")
    from src.decision import DecisionThresholds

    with pytest.raises(ValueError):
        DecisionThresholds(tau_1=0.7, tau_2=0.3)


def test_loss_components_sum_to_total():
    pytest.importorskip("torch")
    import torch

    from src.models.losses import CompositeSegLoss, LossWeights

    weights = LossWeights(ce=1.0, dice=1.0, boundary=0.3, kd=0.0)
    loss = CompositeSegLoss(weights=weights)
    logits = torch.randn(2, 2, 32, 32, requires_grad=True)
    target = torch.randint(0, 2, (2, 32, 32))
    out = loss({"logits": logits, "features": []}, target)
    expected = weights.ce * out["ce"] + weights.dice * out["dice"] + weights.boundary * out["biou"]
    assert torch.allclose(out["total"], expected, atol=1e-5)


def test_frame_outcome_latency_components_sum_to_e2e():
    pytest.importorskip("torch")
    from src.decision import Regime
    from src.pipeline.inference import FrameOutcome

    outcome = FrameOutcome(
        t=0, regime=Regime.ROI, mask=np.zeros((4, 4), dtype=np.uint8),
        factor_B=0.5, factor_C=0.4, factor_R=0.3, decision_D=0.45,
        bandwidth_mbps=100.0, payload_bytes=2048,
        onboard_ms=32.0, tx_ms=10.0, cloud_ms=60.0, fuse_ms=0.5,
    )
    assert abs(outcome.e2e_ms - 102.5) < 1e-9


def test_boundary_iou_in_unit_interval():
    pytest.importorskip("cv2")
    from src.utils.metrics import boundary_iou

    rng = np.random.default_rng(0)
    for _ in range(10):
        pred = rng.integers(0, 2, size=(64, 64))
        target = rng.integers(0, 2, size=(64, 64))
        b = boundary_iou(pred, target)
        assert 0.0 <= b <= 1.0


def test_boundary_iou_identical_masks_equals_one():
    pytest.importorskip("cv2")
    from src.utils.metrics import boundary_iou

    mask = np.random.default_rng(0).integers(0, 2, size=(64, 64))
    assert abs(boundary_iou(mask, mask) - 1.0) < 1e-9
