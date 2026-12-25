# Third-Party Notices

This document distinguishes between original code authored in this repository and third-party source code, runtimes, dependencies, and model weights.

## 1. Repository-Owned Code

All original Rust, PowerShell, Batch, Python integration scripts, and documentation authored in **manga-remake-rs / manga-translator-rs** are licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

- Copyright (c) 2026 KeeE-dor / manga-remake-rs contributors
- Scope: `crates/manga-core`, `crates/manga-gui`, `scripts/package_release.ps1`, `scripts/koharu_layout.py`, `scripts/export_models.py`, `scripts/verify_onnx.py`, `start-rust.bat`, `docs/`, and repository assets authored specifically for this project.

The MIT License does **not** cover any third-party inference code, pretrained/fine-tuned model weights, datasets, or binary runtimes listed below.

---

## 2. Third-Party Vision Code & Model Weights

The local model references below correspond to `scripts/vision/VERSIONS.txt` and `scripts/models.sha256`. Because public GitHub Release packages default to **excluding ~1.6 GB of third-party model weights**, users supplying or redistributing `models/` must review the license obligations for each component independently.

| Component / Model | File(s) & Approx. Size | Upstream Version / Commit | License | Local License / Notice Path | SHA-256 (`scripts/models.sha256`) | Redistribution Notes |
|---|---|---|---|---|---|---|
| **Koharu Layout HighRes** | `models/koharu.safetensors` (~178 MB) | `68077eb09401a46e548190ff2786bd405113ea8b` (fine-tuned from RF-DETR 1.7.0 / RF-DETR Seg 2XL) | Apache-2.0 | `scripts/vision/koharu/LICENSE`, `scripts/vision/koharu/NOTICE` | `03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255` | Must include Apache-2.0 license and NOTICE. Trained on Manga109 images (dataset not distributed; subject to Manga109 terms). |
| **RoMa V2** | `models/roma.pt` (~1,045 MB) | `95c9968145c8906b7b59383258e9f73b02853d89` | Code: MIT; **Weights depend on DINOv3 backbone** | `scripts/vision/roma/LICENSE` | `1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7` | Inference code is MIT, **but weights incorporate/depend on Meta DINOv3**. Confirm compliance with DINOv3 License before redistributing weights. |
| **DINOv3** | `scripts/vision/dino/` | `adc254450203739c8149213a7a69d8d905b4fcfa` | **Meta DINOv3 License (custom, non-OSI)** | `scripts/vision/dino/LICENSE.md` | N/A (source code) | **Special restrictions apply**: distribution of DINO Materials or derivative works must include the full DINOv3 License text, comply with Trade Controls / export regulations, and prohibit military/warfare/nuclear/espionage/illegal-weapons end uses. Different from MIT/Apache-2.0. |
| **MangaJaNai x2** | `models/mangajanai_x2.onnx` (~64 MB) | Upstream MangaJaNai open-source upscaler | Upstream MangaJaNai license (verify before bundling) | Obtain from upstream project | `1D4BECF9357B7F80568F48CD96D63AA120E5CA43964D8132820AE198BA725656` | Verify latest upstream license, attribution, and weight redistribution terms prior to public bundling. |
| **XFeat** | `models/xfeat_backbone.onnx` + `models/xfeat_backbone.onnx.data` (~2.7 MB) | Verlab XFeat | Apache-2.0 | Obtain from upstream project | `86D7D549B380405F208933EFB5202E1584D9762F3A72E06E7ED81CA1436972E0` (`.onnx`) / `D4498528D37BF7C737CCE9C135F9B0340D828BAB7DC808339E50553AC8C1B7D9` (`.data`) | Apache-2.0 compliant; include Apache-2.0 license and attribution if redistributing. |
| **Comic Text Detector (CTD)** | `models/ctd.onnx` (~90 MB) | Upstream `comic-text-detector` | GPL-3.0 (code) / verify upstream weight origin | Obtain from upstream project | `1A86ACE74961413CBD650002E7BB4DCEC4980FFA21B2F19B86933372071D718F` | Strong copyleft (GPL-3.0) considerations apply to upstream code; verify exact weight provenance and license compatibility before redistribution. |
| **ResNet-UNet Bubble Segmentation** | `models/bubble_unet.onnx` (~93.5 MB) | Exported via `scripts/export_models.py` | Verify upstream training weights & license | Obtain from upstream project | `5BA4F1B6856E73E04AE40256F6A1D53F66F8EA7C80441E810C6B54F6F941D13A` | Verify upstream model/checkpoint license and attribution before public distribution. |
| **ResNet50 Matcher** | `models/matcher_resnet50.onnx` (~89.6 MB) | Exported via `scripts/export_models.py` | Verify upstream training weights & license | Obtain from upstream project | `5A3B21B18FEFFE13AB2E939C16EAE694236E9699E64046F3EA606EE017214BDB` | Verify upstream model/checkpoint license and attribution before public distribution. |
| **DINOv2 ViT-S/14** | `models/dinov2_vits14.onnx` (~84.4 MB) | Meta DINOv2 | Apache-2.0 | Obtain from upstream project | `6266C3CD72DB6953CECDCBFEAB9422A9F783D96F1A4E296BA70FFBAC43B54A18` | Apache-2.0 compliant; include Apache-2.0 license and attribution if redistributing. |
| **LaMa Inpainting** *(legacy/reference hash)* | `models/lama.onnx` | Listed in `scripts/models.sha256` | Upstream LaMa license (Apache-2.0 for code; verify weights) | Obtain from upstream project | `107C8306AC1D27C83638D6535846986542DFE2707F1498B1AC9BE25B4A963864` | Not bundled by default in `package_release.ps1`; verify upstream terms if redistributed. |

---

## 3. Major Rust Crates & Binary Runtimes

The application links against open-source Rust crates (resolved in `Cargo.lock`) and optionally loads the DirectML runtime on Windows:

| Component | Typical License | Role in This Project |
|---|---|---|
| **GPUI** (`gpui 0.2`) | Apache-2.0 | Hardware-accelerated desktop UI framework |
| **ONNX Runtime** (`ort 2.0.0-rc.9`) | MIT | Local ONNX model inference bindings |
| **DirectML Redistributable** (`DirectML.dll`) | Microsoft DirectML Redistributable License | Optional GPU acceleration backend on Windows (follow Microsoft redistribution terms when bundling `DirectML.dll`) |
| **image / imageproc** | MIT / Apache-2.0 | Image decoding, pixel buffers, and mask processing |
| **fast_image_resize** | MIT / Apache-2.0 | SIMD-accelerated image resizing |
| **ndarray / nalgebra** | MIT / Apache-2.0 | Tensor and linear algebra operations |
| **rayon** | MIT / Apache-2.0 | Parallel CPU processing |
| **serde / serde_json** | MIT / Apache-2.0 | Configuration and project serialization |
| **thiserror / sha2 / rfd / flume / directories / pathfinding** | MIT / Apache-2.0 | Error handling, SHA-256 verification, native file dialogs, channels, OS paths, and graph matching |

---

## 4. Pre-Distribution Model Weight Checklist

Use this checklist before publishing any archive containing `models/`:

| Asset | Suggested Action for Public Releases | Reason / Compliance Requirement |
|---|---|---|
| `koharu.safetensors` | **Check & Include Notice** | Apache-2.0 (`scripts/vision/koharu/LICENSE` + `NOTICE` required). Note Manga109 training dataset disclaimer. |
| `dinov2_vits14.onnx` | **Check & Include Notice** | Apache-2.0; retain attribution and license text. |
| `xfeat_backbone.onnx` + `.data` | **Check & Include Notice** | Apache-2.0; retain attribution and license text. |
| `roma.pt` | **User-Fetched Recommended** | Code is MIT, **but weights depend on DINOv3**. Must attach `scripts/vision/dino/LICENSE.md` and satisfy Meta DINOv3 export/end-use clauses if redistributed. |
| `scripts/vision/dino/` | **Review Carefully** | Governed by **Meta DINOv3 License** (custom non-OSI terms). Must include full `LICENSE.md` and comply with Trade Controls / prohibited end-use clauses. |
| `ctd.onnx` | **User-Fetched Recommended** | Upstream `comic-text-detector` uses GPL-3.0; verify exact weight provenance and copyleft obligations before bundling. |
| `mangajanai_x2.onnx` | **User-Fetched Recommended** | Verify latest upstream MangaJaNai license and redistribution rules before bundling. |
| `bubble_unet.onnx` | **User-Fetched Recommended** | Verify upstream checkpoint origin and redistribution license before bundling. |
| `matcher_resnet50.onnx` | **User-Fetched Recommended** | Verify upstream checkpoint origin and redistribution license before bundling. |
| `DirectML.dll` | **Verify Redistribution Terms** | Subject to Microsoft DirectML Redistributable License terms. |
