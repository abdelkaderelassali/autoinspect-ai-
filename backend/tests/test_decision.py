from app.services.decision import (CONFORME, MANUAL_REVIEW, NON_CONFORME, DecisionConfig,
                                   evaluate_conformance)
from tests.conftest import make_det

CFG = DecisionConfig(min_conf=0.65, ignore_below=0.40, max_area_px=50, max_area_ratio=0.0)


def test_no_detection_is_conforme():
    assert evaluate_conformance([], cfg=CFG).verdict == CONFORME


def test_small_confirmed_defect_below_tolerance_is_conforme():
    d = evaluate_conformance([make_det("scratch", 0.9, 20)], cfg=CFG)
    assert d.verdict == CONFORME and d.confirmed == 1


def test_area_over_tolerance_is_rejected():
    d = evaluate_conformance([make_det("scratch", 0.9, 40), make_det("dent", 0.8, 30, 1)], cfg=CFG)
    assert d.verdict == NON_CONFORME
    assert d.total_defect_area_px == 70


def test_critical_class_is_rejected_whatever_the_area():
    assert evaluate_conformance([make_det("crack", 0.9, 1)], cfg=CFG).verdict == NON_CONFORME


def test_ambiguous_confidence_requires_manual_review():
    d = evaluate_conformance([make_det("dent", 0.5, 10)], cfg=CFG)
    assert d.verdict == MANUAL_REVIEW and d.ambiguous == 1


def test_noise_below_ignore_threshold_is_dropped():
    assert evaluate_conformance([make_det("crack", 0.3, 999)], cfg=CFG).verdict == CONFORME


def test_patchcore_alert_requires_manual_review():
    for status in ("ANOMALY", "UNCERTAIN"):
        assert evaluate_conformance([], anomaly_status=status, cfg=CFG).verdict == MANUAL_REVIEW
    assert evaluate_conformance([], anomaly_status="NORMAL", cfg=CFG).verdict == CONFORME


def test_confirmed_critical_defect_overrides_ambiguity():
    dets = [make_det("crack", 0.95, 5), make_det("dent", 0.5, 5, 1)]
    assert evaluate_conformance(dets, anomaly_status="ANOMALY", cfg=CFG).verdict == NON_CONFORME


def test_relative_area_tolerance():
    cfg = DecisionConfig(max_area_px=50, max_area_ratio=0.01)
    # 1 % of 640x640 = 4096 px² tolerated
    assert evaluate_conformance([make_det("dent", 0.9, 4000)], image_area=640 * 640, cfg=cfg).verdict == CONFORME
    assert evaluate_conformance([make_det("dent", 0.9, 5000)], image_area=640 * 640, cfg=cfg).verdict == NON_CONFORME
