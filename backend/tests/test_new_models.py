import numpy as np
import keras

from scripts import models_multidb as M
from scripts.train_multidb import SparseFocalLoss


def test_cnn_transformer_shapes_and_probability_output():
    model = M.build("cnn_transformer")
    x = np.random.default_rng(42).normal(size=(4, 720, 1)).astype(np.float32)
    probs = np.asarray(model(x, training=False))
    assert tuple(model.inputs[0].shape) == (None, 720, 1)
    assert tuple(model.outputs[0].shape) == (None, 4)
    assert probs.shape == (4, 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_cnn_transformer_rr_shapes_and_probability_output():
    model = M.build("cnn_transformer_rr")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 720, 1)).astype(np.float32)
    rr = rng.normal(size=(4, 5)).astype(np.float32)
    probs = np.asarray(model([x, rr], training=False))
    assert tuple(model.inputs[0].shape) == (None, 720, 1)
    assert tuple(model.inputs[1].shape) == (None, 5)
    assert tuple(model.outputs[0].shape) == (None, 4)
    assert probs.shape == (4, 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_gamma_zero_focal_loss_matches_sparse_cross_entropy():
    y_true = np.asarray([0, 1, 2, 3], dtype=np.int32)
    y_pred = np.asarray([
        [0.70, 0.10, 0.10, 0.10],
        [0.10, 0.60, 20. / 100.0, 0.10],
        [0.05, 0.10, 0.75, 0.10],
        [0.10, 0.10, 0.15, 0.65],
    ], dtype=np.float32)

    focal = SparseFocalLoss(gamma=0.0, reduction="mean")
    ce = keras.losses.SparseCategoricalCrossentropy(
        from_logits=False, reduction="mean"
    )
    focal_value = float(focal(y_true, y_pred).numpy())
    ce_value = float(ce(y_true, y_pred).numpy())
    assert abs(focal_value - ce_value) <= 1e-5
