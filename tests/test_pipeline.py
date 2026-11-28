import numpy as np
import pandas as pd
import torch
from PIL import Image

from retina.data import crop_fundus, split_patients
from retina.explain import grad_cam
from retina.metrics import optimize_thresholds, qwk, to_grades
from retina.utils import build_model


def test_crop_fundus_removes_border_and_squares():
    arr = np.zeros((100, 160, 3), np.uint8)
    arr[10:90, 40:120] = 200  # bright "retina" with black borders
    out = crop_fundus(Image.fromarray(arr), 64)
    assert out.size == (64, 64)
    assert np.asarray(out).mean() > 150


def test_to_grades_and_qwk():
    assert to_grades(np.array([-1, 0.4, 0.6, 1.6, 2.7, 3.9])).tolist() == [0, 0, 1, 2, 3, 4]
    y = np.array([0, 1, 2, 3, 4])
    assert qwk(y, y) == 1.0


def test_threshold_optimization_does_not_hurt():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 500)
    scores = y * 0.8 + rng.normal(0, 0.4, 500)  # systematically under-predicted
    thr = optimize_thresholds(scores, y)
    assert qwk(y, to_grades(scores, thr)) >= qwk(y, to_grades(scores))


def test_patient_split_keeps_both_eyes_together():
    df = pd.DataFrame({"patient": np.repeat(np.arange(50), 2), "eye": ["left", "right"] * 50, "grade": 0})
    s = split_patients(df)
    for split in s.values():
        assert (split.groupby("patient").size() == 2).all()
    assert sum(len(v) for v in s.values()) == 100


def test_model_and_gradcam():
    model = build_model("resnet18", pretrained=False).eval()
    x = torch.randn(1, 3, 128, 128)
    assert model(x).shape == (1, 1)
    cam, score = grad_cam(model, x)
    assert cam.shape == (128, 128) and 0 <= cam.min() and cam.max() <= 1
