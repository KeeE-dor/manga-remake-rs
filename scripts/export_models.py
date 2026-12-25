#!/usr/bin/env python3
"""Milestone 0: Export PyTorch models to ONNX (offline local + optional online)."""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional, Sequence
from urllib.parse import urlparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


def resolve_paths() -> tuple[Path, Path, Path]:
    """Resolve project root, manga-remake-ui dir, and models dir with Windows/Unicode safety."""
    scripts_dir = Path(__file__).resolve().parent
    rs_dir = scripts_dir.parent
    project_root = rs_dir.parent
    models_dir = rs_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Ensure both project_root (for ResNetUNet.py) and rs_dir are importable.
    for p in (str(project_root), str(rs_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    return project_root, rs_dir, models_dir


def _extract_state_dict(raw: object) -> dict:
    """Extract model state_dict from raw checkpoint formats."""
    if isinstance(raw, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
            if key in raw and isinstance(raw[key], dict):
                raw = raw[key]
                break
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported checkpoint structure: {type(raw).__name__}")

    cleaned = {}
    for k, v in raw.items():
        nk = k[7:] if k.startswith("module.") else k
        cleaned[nk] = v
    return cleaned


def _convert_state_dict_to_fp32(state_dict: dict) -> dict:
    """Cast floating-point tensors in state_dict to float32."""
    out = {}
    for k, v in state_dict.items():
        if torch.is_tensor(v) and v.is_floating_point():
            out[k] = v.float()
        else:
            out[k] = v
    return out


class ResNet50EmbeddingWrapper(nn.Module):
    """ResNet50 backbone without fc head, outputting L2-normalized 2048-d embeddings."""

    def __init__(self, weights_path: Optional[Path] = None) -> None:
        super().__init__()
        backbone = models.resnet50(weights=None)
        if weights_path is not None:
            raw = torch.load(os.fspath(weights_path), map_location="cpu")
            state_dict = _convert_state_dict_to_fp32(_extract_state_dict(raw))
            state_dict.pop("fc.weight", None)
            state_dict.pop("fc.bias", None)
            missing, unexpected = backbone.load_state_dict(state_dict, strict=False)
            non_fc_missing = [m for m in missing if not m.startswith("fc.")]
            if non_fc_missing:
                print(f"[WARN] ResNet50 missing keys: {non_fc_missing}")
            if unexpected:
                print(f"[WARN] ResNet50 unexpected keys: {unexpected}")

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = F.normalize(x, p=2, dim=1, eps=1e-12)
        return x


def export_bubble_unet(project_root: Path, models_dir: Path) -> Path:
    """Offline export of bubble_unet.onnx from ResNetUNet + fp16 local checkpoint."""
    from ResNetUNet import ResNetUNet  # type: ignore

    ckpt_path = project_root / "weight" / "20260111_051417_best_loss_0.0260_fp16.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Bubble UNet checkpoint not found: {ckpt_path}")

    model = ResNetUNet(n_channels=3, n_classes=1, local_model=True)
    raw = torch.load(os.fspath(ckpt_path), map_location="cpu")
    state_dict = _convert_state_dict_to_fp32(_extract_state_dict(raw))
    model.load_state_dict(state_dict, strict=False)
    model = model.float().eval()

    out_path = models_dir / "bubble_unet.onnx"
    dummy_input = torch.randn(1, 3, 512, 512, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        os.fspath(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch"},
            "output": {0: "batch"},
        },
    )
    print(f"[OK] Exported {out_path}")
    return out_path


def export_matcher_resnet50(project_root: Path, models_dir: Path) -> Path:
    """Offline export of matcher_resnet50.onnx without fc head (L2-normalized 2048-d)."""
    ckpt_path = project_root / "pth" / "resnet50-11ad3fa6.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"ResNet50 checkpoint not found: {ckpt_path}")

    model = ResNet50EmbeddingWrapper(weights_path=ckpt_path).float().eval()
    out_path = models_dir / "matcher_resnet50.onnx"
    dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        os.fspath(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={
            "input": {0: "batch"},
            "embedding": {0: "batch"},
        },
    )
    print(f"[OK] Exported {out_path}")
    return out_path


def _build_mirror_urls(url: str, mirrors: Sequence[str]) -> List[str]:
    """Generate candidate URLs prioritizing configured mirror proxies."""
    parsed = urlparse(url)
    candidates: List[str] = []
    host = parsed.netloc.lower()

    if "github.com" in host or "githubusercontent.com" in host:
        for m in mirrors:
            if "gh-proxy" in m or "ghproxy" in m:
                prefix = m.rstrip("/") + "/"
                candidates.append(prefix + url)
    elif "huggingface.co" in host:
        for m in mirrors:
            if "hf-mirror" in m:
                prefix = m.rstrip("/")
                candidates.append(url.replace("https://huggingface.co", prefix))

    candidates.append(url)
    seen = set()
    unique = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def download_with_resume(
    url: str,
    dest_path: Path,
    mirrors: Sequence[str] = ("https://gh-proxy.com/", "https://hf-mirror.com/"),
    chunk_size: int = 1024 * 1024,
    timeout: float = 30.0,
) -> Path:
    """Download file with mirror fallback and HTTP Range resume support."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = Path(os.fspath(dest_path) + ".part")
    urls = _build_mirror_urls(url, mirrors)
    last_err: Optional[Exception] = None

    for candidate in urls:
        try:
            existing_size = part_path.stat().st_size if part_path.exists() else 0
            headers = {"User-Agent": "manga-remake-ui-exporter/1.0"}
            if existing_size > 0:
                headers["Range"] = f"bytes={existing_size}-"

            req = urllib.request.Request(candidate, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing_size > 0 and status == 206) else "wb"
                with open(os.fspath(part_path), mode) as fp:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        fp.write(chunk)

            if part_path.exists():
                os.replace(os.fspath(part_path), os.fspath(dest_path))
            return dest_path
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            print(f"[WARN] Download failed from {candidate}: {exc}")

    raise RuntimeError(f"All download candidates failed for {url}: {last_err}")


def export_dinov2(models_dir: Path, mirrors: Sequence[str]) -> Optional[Path]:
    """Optional online export for DINOv2 (dinov2_vits14)."""
    out_path = models_dir / "dinov2_vits14.onnx"
    try:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
        model = model.float().eval()
        dummy = torch.randn(1, 3, 518, 518, dtype=torch.float32)
        torch.onnx.export(
            model,
            dummy,
            os.fspath(out_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["embedding"],
            dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        )
        print(f"[OK] Exported {out_path}")
        return out_path
    except Exception as exc:
        print(f"[WARN] Optional export --dinov2 skipped/failed (mirrors={list(mirrors)}): {exc}")
        return None


def export_xfeat(models_dir: Path, mirrors: Sequence[str]) -> Optional[Path]:
    """Optional online export for XFeat."""
    out_path = models_dir / "xfeat.onnx"
    try:
        model = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, trust_repo=True)
        model = model.float().eval()
        dummy = torch.randn(1, 3, 480, 640, dtype=torch.float32)
        torch.onnx.export(
            model,
            dummy,
            os.fspath(out_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        )
        print(f"[OK] Exported {out_path}")
        return out_path
    except Exception as exc:
        print(f"[WARN] Optional export --xfeat skipped/failed (mirrors={list(mirrors)}): {exc}")
        return None


def export_ctd(models_dir: Path, mirrors: Sequence[str]) -> Optional[Path]:
    """Optional online download/export for Comic Text Detector (CTD)."""
    cache_path = models_dir / "cache" / "comictextdetector.pt"
    url = "https://github.com/zyddnys/comic-text-detector/releases/download/mc/comictextdetector.pt"
    try:
        download_with_resume(url, cache_path, mirrors=mirrors)
        print(f"[INFO] Downloaded CTD weights to {cache_path}; ONNX graph export requires CTD repo module.")
        return cache_path
    except Exception as exc:
        print(f"[WARN] Optional export --ctd skipped/failed: {exc}")
        return None


def export_mangajanai(models_dir: Path, mirrors: Sequence[str]) -> Optional[Path]:
    """Optional online download/export for MangaJaNai."""
    cache_path = models_dir / "cache" / "mangajanai_info.json"
    url = "https://huggingface.co/datasets/caa1211/MangaJaNai/resolve/main/README.md"
    try:
        download_with_resume(url, cache_path, mirrors=mirrors)
        print(f"[INFO] Fetched MangaJaNai metadata to {cache_path}; ONNX export pending model weights.")
        return cache_path
    except Exception as exc:
        print(f"[WARN] Optional export --mangajanai skipped/failed: {exc}")
        return None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export models to ONNX for manga-remake-ui.")
    parser.add_argument("--all", action="store_true", help="Export offline models (and optional if requested).")
    parser.add_argument("--unet", action="store_true", help="Export offline bubble_unet.onnx.")
    parser.add_argument("--resnet50", action="store_true", help="Export offline matcher_resnet50.onnx.")
    parser.add_argument("--dinov2", action="store_true", help="Optional online export for DINOv2.")
    parser.add_argument("--xfeat", action="store_true", help="Optional online export for XFeat.")
    parser.add_argument("--ctd", action="store_true", help="Optional online download/export for CTD.")
    parser.add_argument("--mangajanai", action="store_true", help="Optional online download/export for MangaJaNai.")
    parser.add_argument(
        "--mirrors",
        nargs="*",
        default=["https://gh-proxy.com/", "https://hf-mirror.com/"],
        help="Mirror prefixes for GitHub/HuggingFace downloads.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    project_root, _, models_dir = resolve_paths()

    no_flag = not any(
        [args.all, args.unet, args.resnet50, args.dinov2, args.xfeat, args.ctd, args.mangajanai]
    )
    run_offline_unet = args.all or args.unet or no_flag
    run_offline_resnet50 = args.all or args.resnet50 or no_flag

    failures: List[str] = []

    if run_offline_unet:
        try:
            export_bubble_unet(project_root, models_dir)
        except Exception as exc:
            failures.append(f"bubble_unet: {exc}")
            print(f"[ERROR] bubble_unet export failed: {exc}")

    if run_offline_resnet50:
        try:
            export_matcher_resnet50(project_root, models_dir)
        except Exception as exc:
            failures.append(f"matcher_resnet50: {exc}")
            print(f"[ERROR] matcher_resnet50 export failed: {exc}")

    # Optional online exports: never abort already-exported local models.
    if args.dinov2:
        export_dinov2(models_dir, args.mirrors)
    if args.xfeat:
        export_xfeat(models_dir, args.mirrors)
    if args.ctd:
        export_ctd(models_dir, args.mirrors)
    if args.mangajanai:
        export_mangajanai(models_dir, args.mirrors)

    if failures:
        print(f"[FAIL] Offline exports failed: {'; '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
