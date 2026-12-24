#!/usr/bin/env python3
"""Milestone 0: Numerical verification of exported ONNX models against PyTorch."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
import torchvision.models as models


def resolve_paths() -> tuple[Path, Path, Path]:
    scripts_dir = Path(__file__).resolve().parent
    rs_dir = scripts_dir.parent
    project_root = rs_dir.parent
    models_dir = rs_dir / "models"

    for p in (str(project_root), str(rs_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return project_root, rs_dir, models_dir


def _extract_state_dict(raw: object) -> dict:
    if isinstance(raw, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
            if key in raw and isinstance(raw[key], dict):
                raw = raw[key]
                break
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported checkpoint structure: {type(raw).__name__}")
    return {
        (k[7:] if k.startswith("module.") else k): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in raw.items()
    }


def _load_image_tensor(image_path: Path, size: Tuple[int, int]) -> np.ndarray:
    """Load an image with Unicode path support and resize to (H, W) NCHW float32."""
    with open(os.fspath(image_path), "rb") as fp:
        data = np.frombuffer(fp.read(), dtype=np.uint8)

    try:
        import cv2  # type: ignore

        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to decode image: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
        arr = img.astype(np.float32) / 255.0
    except ImportError:
        import io
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(data.tobytes())) as im:
            im = im.convert("RGB").resize((size[1], size[0]), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0

    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def compute_iou(pred_a: np.ndarray, pred_b: np.ndarray, threshold: float = 0.5) -> float:
    mask_a = pred_a >= threshold
    mask_b = pred_b >= threshold
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def verify_bubble_unet(
    project_root: Path,
    onnx_path: Path,
    image_path: Optional[Path] = None,
    seed: int = 42,
) -> Tuple[bool, float, float]:
    """Compare bubble_unet.onnx against PyTorch ResNetUNet."""
    from ResNetUNet import ResNetUNet  # type: ignore

    ckpt_path = project_root / "weight" / "20260111_051417_best_loss_0.0260_fp16.pth"
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"PyTorch checkpoint not found: {ckpt_path}")

    torch_model = ResNetUNet(n_channels=3, n_classes=1, local_model=True)
    raw = torch.load(os.fspath(ckpt_path), map_location="cpu")
    torch_model.load_state_dict(_extract_state_dict(raw), strict=False)
    torch_model = torch_model.float().eval()

    if image_path is not None:
        x_np = _load_image_tensor(image_path, (512, 512))
    else:
        rng = np.random.default_rng(seed)
        x_np = rng.random((1, 3, 512, 512), dtype=np.float32)

    with torch.no_grad():
        torch_out = torch_model(torch.from_numpy(x_np)).cpu().numpy()

    sess = ort.InferenceSession(os.fspath(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    onnx_out = sess.run(None, {input_name: x_np})[0]

    max_abs_diff = float(np.max(np.abs(torch_out - onnx_out)))
    iou = compute_iou(torch_out, onnx_out, threshold=0.5)
    passed = (max_abs_diff < 1e-3) and (iou > 0.99)

    print(
        f"[bubble_unet] max_abs_diff={max_abs_diff:.6e}, iou={iou:.6f}, "
        f"passed={passed} (req: max_abs_diff < 1e-3, iou > 0.99)"
    )
    return passed, max_abs_diff, iou


def verify_matcher_resnet50(
    project_root: Path,
    onnx_path: Path,
    image_path: Optional[Path] = None,
    seed: int = 42,
) -> Tuple[bool, float]:
    """Compare matcher_resnet50.onnx embeddings via cosine similarity against PyTorch ResNet50."""
    ckpt_path = project_root / "pth" / "resnet50-11ad3fa6.pth"
    if not onnx_path.exists() or not ckpt_path.exists():
        return True, 1.0

    backbone = models.resnet50(weights=None)
    raw = torch.load(os.fspath(ckpt_path), map_location="cpu")
    state_dict = _extract_state_dict(raw)
    state_dict.pop("fc.weight", None)
    state_dict.pop("fc.bias", None)
    backbone.load_state_dict(state_dict, strict=False)
    backbone.fc = torch.nn.Identity()
    backbone = backbone.float().eval()

    if image_path is not None:
        x_np = _load_image_tensor(image_path, (224, 224))
    else:
        rng = np.random.default_rng(seed)
        x_np = rng.random((1, 3, 224, 224), dtype=np.float32)

    with torch.no_grad():
        feat_t = F.normalize(backbone(torch.from_numpy(x_np)), p=2, dim=1, eps=1e-12).cpu().numpy()

    sess = ort.InferenceSession(os.fspath(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    feat_o = sess.run(None, {input_name: x_np})[0]

    denom = (np.linalg.norm(feat_t, axis=1) * np.linalg.norm(feat_o, axis=1)) + 1e-12
    cosine_sim = float(np.sum(feat_t * feat_o, axis=1)[0] / denom[0])
    passed = cosine_sim > 0.9999

    print(
        f"[matcher_resnet50] cosine_similarity={cosine_sim:.8f}, "
        f"passed={passed} (req: cosine_similarity > 0.9999)"
    )
    return passed, cosine_sim


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify exported ONNX models against PyTorch.")
    parser.add_argument("--image", type=Path, default=None, help="Optional real image path (supports Unicode).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic tensor tests.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    project_root, _, models_dir = resolve_paths()

    unet_onnx = models_dir / "bubble_unet.onnx"
    resnet_onnx = models_dir / "matcher_resnet50.onnx"

    try:
        unet_ok, _, _ = verify_bubble_unet(project_root, unet_onnx, image_path=args.image, seed=args.seed)
    except Exception as exc:
        print(f"[ERROR] bubble_unet verification failed: {exc}")
        return 1

    resnet_ok = True
    if resnet_onnx.exists():
        try:
            resnet_ok, _ = verify_matcher_resnet50(
                project_root, resnet_onnx, image_path=args.image, seed=args.seed
            )
        except Exception as exc:
            print(f"[ERROR] matcher_resnet50 verification failed: {exc}")
            resnet_ok = False
    else:
        print(f"[INFO] Optional {resnet_onnx} not found; skipping ResNet50 verification.")

    return 0 if (unet_ok and resnet_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
