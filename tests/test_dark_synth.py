import numpy as np

from tools.dark_synth import augment_dark, distractor_screen, phone_dark_ui, text_canvas, two_thumbs

QUAD = np.array([[200, 150], [280, 160], [270, 330], [190, 320]], np.float32)


def _img():
    rng = np.random.default_rng(1)
    return (rng.random((480, 512)) * 60 + 80).astype(np.uint8)


def test_text_canvas_is_dark_with_bright_text():
    c = text_canvas(240, 112, np.random.default_rng(0))
    assert c.shape == (240, 112) and c.dtype == np.uint8
    assert np.median(c) < 60 and c.max() > 150


def test_phone_dark_ui_paints_only_inside_the_quad():
    img = _img()
    out = phone_dark_ui(img.copy(), QUAD, np.random.default_rng(0))
    changed = out != img
    ys, xs = np.nonzero(changed)
    assert changed.any()
    assert xs.min() >= QUAD[:, 0].min() - 2 and xs.max() <= QUAD[:, 0].max() + 2
    assert ys.min() >= QUAD[:, 1].min() - 2 and ys.max() <= QUAD[:, 1].max() + 2


def test_distractor_keeps_the_phone_in_front():
    img = _img()
    import cv2
    m = np.zeros(img.shape, np.uint8)
    cv2.fillPoly(m, [QUAD.astype(np.int32)], 1)
    for s in range(10):
        out = distractor_screen(img.copy(), QUAD, np.random.default_rng(s))
        assert (out[m > 0] == img[m > 0]).all()


def test_augment_dark_on_negative_and_thumbs():
    img = _img()
    out = augment_dark(img.copy(), None, np.random.default_rng(3), p_distract=1.0)
    assert out.shape == img.shape and (out != img).any()
    out = two_thumbs(img.copy(), QUAD, np.random.default_rng(0))
    assert (out != img).any()
