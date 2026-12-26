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


def verify_matcher_resnet50(
    project_root: Path,
    onnx_path: Path,
    image_path: Optional[Path] = None,
    seed: int = 42,
) -> Tuple[bool, Optional[float]]:
    """Compare matcher_resnet50.onnx embeddings via cosine similarity against PyTorch ResNet50."""
    ckpt_path = project_root / "pth" / "resnet50-11ad3fa6.pth"
    if not onnx_path.exists():
        print(f"[WARN] Missing ONNX model {onnx_path}; skipping matcher_resnet50 verification.")
        return True, None
    if not ckpt_path.exists():
        print(f"[WARN] Missing ResNet50 checkpoint {ckpt_path}; skipping matcher_resnet50 verification.")
        return True, None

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


_ONNX_CONTRACTS = (
    {
        "filename": "dinov2_vits14.onnx",
        "input_name": "pixel_values",
        "input_shape": (1, 3, 224, 224),
        "output_name": "last_hidden_state",
        "output_rank": 3,
        "output_dim1": 257,
        "output_dim2": 384,
    },
    {
        "filename": "xfeat_backbone.onnx",
        "input_name": "image",
        "input_shape": (1, 3, 480, 640),
        "output_name": "descriptors",
        "output_rank": 4,
        "output_dim1": 64,
        "extra_outputs": ("heatmap", "reliability"),
    },
    {
        "filename": "ctd.onnx",
        "input_name": "images",
        "input_shape": (1, 3, 1024, 1024),
        "output_name": "seg",
        "output_rank": 4,
        "output_dim1": 1,
    },
)


def verify_onnx_contract(models_dir: Path, spec: dict, seed: int = 42) -> bool:
    """Verify ONNX Runtime input/output names, ranks, shapes, and finiteness for a model."""
    filename = spec["filename"]
    onnx_path = models_dir / filename
    if not onnx_path.exists():
        print(f"[INFO] Optional {onnx_path} not found; skipping {filename} contract check.")
        return True

    sess = ort.InferenceSession(os.fspath(onnx_path), providers=["CPUExecutionProvider"])
    inputs = {i.name: i for i in sess.get_inputs()}
    outputs = {o.name: o for o in sess.get_outputs()}
    in_name = spec["input_name"]
    out_name = spec["output_name"]
    if in_name not in inputs or len(inputs[in_name].shape) != 4:
        print(f"[ERROR] [{filename}] invalid input contract: expected rank-4 '{in_name}', got {list(inputs)}")
        return False
    required_outs = (out_name, *spec.get("extra_outputs", ()))
    missing_outs = [name for name in required_outs if name not in outputs]
    if missing_outs:
        print(f"[ERROR] [{filename}] missing output tensors {missing_outs}; got {list(outputs)}")
        return False

    x_np = np.random.default_rng(seed).random(spec["input_shape"], dtype=np.float32)
    run_outs = sess.run(list(required_outs), {in_name: x_np})
    primary = run_outs[0]
    if primary.ndim != spec["output_rank"] or not np.isfinite(primary).all():
        print(f"[ERROR] [{filename}] invalid output '{out_name}': shape={primary.shape}, finite={bool(np.isfinite(primary).all())}")
        return False
    if spec.get("output_dim1") is not None and primary.shape[1] != spec["output_dim1"]:
        print(f"[ERROR] [{filename}] '{out_name}' dim[1]={primary.shape[1]} != {spec['output_dim1']}")
        return False
    if spec.get("output_dim2") is not None and primary.shape[2] != spec["output_dim2"]:
        print(f"[ERROR] [{filename}] '{out_name}' dim[2]={primary.shape[2]} != {spec['output_dim2']}")
        return False

    print(f"[OK] [{filename}] contract passed: {in_name}{list(spec['input_shape'])} -> {out_name}{list(primary.shape)}")
    return True


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify exported ONNX models against PyTorch.")
    parser.add_argument("--image", type=Path, default=None, help="Optional real image path (supports Unicode).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic tensor tests.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    project_root, _, models_dir = resolve_paths()

    resnet_onnx = models_dir / "matcher_resnet50.onnx"

    all_ok = True
    if resnet_onnx.exists():
        try:
            all_ok &= verify_matcher_resnet50(
                project_root, resnet_onnx, image_path=args.image, seed=args.seed
            )[0]
        except Exception as exc:
            print(f"[ERROR] matcher_resnet50 verification failed: {exc}")
            all_ok = False
    else:
        print(f"[INFO] Optional {resnet_onnx} not found; skipping ResNet50 verification.")

    for spec in _ONNX_CONTRACTS:
        try:
            all_ok &= verify_onnx_contract(models_dir, spec, seed=args.seed)
        except Exception as exc:
            print(f"[ERROR] [{spec['filename']}] contract verification failed: {exc}")
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
