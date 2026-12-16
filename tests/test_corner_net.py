from __future__ import annotations

import numpy as np
import pytest

# torch and torchvision are in the optional train group (pyproject.toml); the Frame has neither
torch = pytest.importorskip('torch')
pytest.importorskip('torchvision')

from fip.corner_net import CROP_SIZE, CornerNet, dsnt_numpy, extract_square_crop  # noqa: E402
from tools.corner_train import CornerNetModel, canonical_quad, corner_loss, dsnt_torch  # noqa: E402


def test_dsnt_numpy_matches_torch_and_locates_peak():
    hm = np.full((4, 64, 64), -10.0, dtype=np.float32)
    targets = [(10, 12), (50, 14), (48, 52), (12, 50)]
    for k, (x, y) in enumerate(targets):
        hm[k, y, x] = 10.0
    c_np = dsnt_numpy(hm)
    c_th, _ = dsnt_torch(torch.from_numpy(hm)[None])
    assert np.allclose(c_np, c_th[0].numpy(), atol=1e-5)
    for k, (x, y) in enumerate(targets):
        assert c_np[k, 0] == pytest.approx((x + 0.5) / 64, abs=1e-3)
        assert c_np[k, 1] == pytest.approx((y + 0.5) / 64, abs=1e-3)


def test_corner_loss_is_180_degree_invariant():
    torch.manual_seed(0)
    hm = torch.randn(2, 4, 64, 64)
    pres = torch.tensor([[2.0], [1.5]])
    gt = torch.tensor([
        [[0.2, 0.2], [0.8, 0.2], [0.8, 0.5], [0.2, 0.5]],
        [[0.3, 0.1], [0.7, 0.1], [0.7, 0.9], [0.3, 0.9]],
    ], dtype=torch.float32)
    gt_pres = torch.ones(2)
    l0, _ = corner_loss(hm, pres, gt, gt_pres)
    l1, _ = corner_loss(hm, pres, torch.roll(gt, 2, dims=1), gt_pres)
    assert float(l0) == pytest.approx(float(l1), rel=1e-5)


def test_canonical_quad_puts_long_edges_on_01_and_23():
    # Vertical rectangle: short top/bottom (100), long sides (200)
    q = np.array([[100, 100], [200, 100], [200, 300], [100, 300]], dtype=np.float32)
    c = canonical_quad(q)
    d01 = np.linalg.norm(c[1] - c[0])
    d12 = np.linalg.norm(c[2] - c[1])
    assert d01 == pytest.approx(200.0, abs=1e-3)
    assert d12 == pytest.approx(100.0, abs=1e-3)


def test_corner_net_onnx_roundtrip_matches_pytorch(tmp_path):
    net = CornerNetModel(pretrained=False).eval()
    onnx_path = str(tmp_path / 'corners.onnx')
    dummy = torch.zeros(1, 1, CROP_SIZE, CROP_SIZE)
    torch.onnx.export(
        net, dummy, onnx_path,
        input_names=['image'], output_names=['heatmaps', 'presence'],
        opset_version=17, dynamo=False,
    )
    crop = np.random.default_rng(42).integers(0, 256, (CROP_SIZE, CROP_SIZE), dtype=np.uint8)
    with torch.no_grad():
        x = torch.from_numpy(crop.astype(np.float32)[None, None] / 255.0 - 0.5)
        hm_th, pr_th = net(x)
        c_th, _ = dsnt_torch(hm_th)
        p_th = float(torch.sigmoid(pr_th).item())
    cn = CornerNet(onnx_path)
    c_cv, p_cv = cn.predict_crop(crop)
    assert np.allclose(c_cv, c_th[0].numpy(), atol=1e-3)
    assert p_cv == pytest.approx(p_th, abs=1e-3)


def test_extract_square_crop_handles_out_of_bounds_padding():
    img = np.full((100, 100), 200, dtype=np.uint8)
    crop = extract_square_crop(img, -20, -20, 100, out_size=100)
    assert crop.shape == (100, 100)
    assert crop[0, 0] == 0
    assert crop[50, 50] == 200


def test_synth_screen_ui_preserves_exterior_and_alters_screen():
    from tools.corner_train import synth_screen_ui
    img = np.full((300, 400), 220, dtype=np.uint8)
    q = np.array([[100, 90], [300, 90], [300, 190], [100, 190]], dtype=np.float32)
    rng = np.random.default_rng(123)
    for _ in range(8):
        out = synth_screen_ui(img, q, rng)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert out[10, 10] == 220
        assert not np.array_equal(out[110:170, 120:280], img[110:170, 120:280])


def test_decode_4peaks_recovers_subpixel_corners_at_arbitrary_angle():
    from fip.corner_net import decode_4peaks_numpy
    from fip.detect import clockwise
    H, W = 64, 64
    ys = (np.arange(H) + 0.5) / H
    xs = (np.arange(W) + 0.5) / W
    gy, gx = np.meshgrid(ys, xs, indexing='ij')
    gt = clockwise(np.array([[0.23, 0.31], [0.71, 0.22], [0.78, 0.67], [0.29, 0.76]], dtype=np.float64))
    hm = np.zeros((H, W), dtype=np.float64)
    sx, sy = 1.6 / W, 1.6 / H
    for cx, cy in gt:
        hm = np.maximum(hm, np.exp(-0.5 * (((gx - cx) / sx) ** 2 + ((gy - cy) / sy) ** 2)))
    logits = np.log(np.clip(hm, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(hm, 1e-4, 1.0 - 1e-4)))
    pred = decode_4peaks_numpy(logits)
    assert pred is not None
    err = min(np.linalg.norm((pred - np.roll(gt, s, axis=0)) * 256.0, axis=1).max() for s in range(4))
    assert err < 0.5, f'sub-pixel peak error too large: {err:.3f} px'


def test_downscaling_train_warp_looks_like_the_inference_resize():
    # warpAffine ignores INTER_AREA; without a prefilter a 0.4x crop of noise keeps about
    # twice the contrast of the cv2.resize(INTER_AREA) crop inference sees.
    import cv2
    from fip.corner_net import CROP_SIZE, extract_square_crop
    from tools.corner_train import warp_crop
    img = (np.random.default_rng(0).random((700, 700)) * 255).astype(np.uint8)
    side = 640
    scale = CROP_SIZE / side
    M = np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0]])
    train = warp_crop(img, M, scale).astype(float)
    infer = extract_square_crop(img, 0, 0, side, CROP_SIZE).astype(float)
    raw = cv2.warpAffine(img, M, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR).astype(float)
    assert abs(train.std() / infer.std() - 1.0) < 0.25
    assert raw.std() / infer.std() > 1.5


def test_blob_corners_uses_cornernet_on_mask_patches_without_a_quad():
    """A coarse-mask patch that fit_quad can't turn into a quad gets CornerNet's quad,
    but only when its centre lies in the patch's box (fip.corner_net.HybridScreenNet)."""
    import types
    from fip.corner_net import HybridScreenNet

    hyb = HybridScreenNet.__new__(HybridScreenNet)
    hyb.min_area = 250.0
    hyb.coarse = types.SimpleNamespace(threshold=0.5)
    img = np.zeros((400, 400), np.uint8)
    p = np.zeros((100, 100), np.float32)
    p[40:52, 30:60] = 1.0                                   # patch at x 120-240, y 160-208 full size
    inside = np.array([[130, 165], [230, 165], [230, 205], [130, 205]], float)
    outside = inside + [200, 150]
    for quad, n in ((inside, 1), (outside, 0)):
        hyb.corners = types.SimpleNamespace(predict_in_box=lambda *a, q=quad, **k: (q.copy(), 0.99))
        assert len(hyb._blob_quads(p, img, 0.25)) == n
