import numpy as np
from src.pipeline import WEIGHTS, classify, overlay, rainfall_erosivity, to_classes, factor_water_distance


def test_weights_match_paper_ratios():
    w = np.array(list(WEIGHTS.values()))
    assert abs(w.sum() - 1) < 1e-3
    assert np.allclose(w * 35, [1, 2, 3, 3, 15, 7, 4], atol=0.01)


def test_classify_edges_and_nan():
    x = np.array([0, 5, 14.9, 25, 40, np.nan])
    out = classify(x, [5, 15, 25, 35], [1, 2, 3, 4, 5])
    assert out[:5].tolist() == [1, 2, 2, 4, 5]
    assert np.isnan(out[5])


def test_overlay_is_weighted_mean():
    s = {k: np.full((2, 2), 3.0) for k in WEIGHTS}
    assert np.allclose(overlay(s, WEIGHTS), 3.0)


def test_water_distance_scores():
    water = np.zeros((1, 12), bool); water[0, 0] = True
    _, score = factor_water_distance(water)
    assert score[0, 0] == 5 and score[0, 1] == 3 and score[0, -1] == 1  # 30 m -> 30-80 band


def test_erosivity_monotonic():
    p = np.array([900, 1100, 1300.0])
    assert np.all(np.diff(rainfall_erosivity(p)) > 0)


def test_to_classes_keeps_nodata_zero():
    idx = np.array([0.1, 0.5, 0.9, np.nan])
    c = to_classes(idx, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    assert c.tolist() == [1, 3, 5, 0]
