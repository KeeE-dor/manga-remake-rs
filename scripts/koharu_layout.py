import sys,os,gc,site,glob as _glob
from pathlib import Path
_exe_dir = Path(sys.executable).parent
_py_roots = []
for _r in (_exe_dir, _exe_dir.parent, Path(sys.prefix), Path(getattr(sys, 'base_prefix', sys.prefix))):
    if _r not in _py_roots:
        _py_roots.append(_r)
for _r in _py_roots:
    for _cand in (
        _r / 'Lib' / 'site-packages',
        *_glob.glob(str(_r / 'lib' / 'python*' / 'site-packages')),
        *_glob.glob(str(_r / 'lib' / 'python*' / 'dist-packages')),
        _r / 'lib' / 'python3' / 'dist-packages',
    ):
        _s = str(_cand)
        if os.path.isdir(_s) and _s not in sys.path:
            site.addsitedir(_s)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NO_ALBUMENTATIONS_UPDATE='1',RFDETR_NO_TELEMETRY='1',DO_NOT_TRACK='1',YOLO_OFFLINE='true')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','max_split_size_mb:128')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')

def check_dependencies():
    import importlib
    required = (
        ('torch', 'torch'), ('torchvision', 'torchvision'), ('einops', 'einops'), ('rich', 'rich'),
        ('rfdetr', 'rfdetr'),
        ('safetensors', 'safetensors'),
        ('cv2', 'opencv-python'),
    )
    missing = []
    errors = []
    for mod, pkg in required:
        try:
            importlib.import_module(mod)
        except Exception as exc:
            missing.append(f'{mod} ({pkg})' if pkg != mod else mod)
            errors.append(f'{mod}: {type(exc).__name__}: {exc}')
    if missing:
        print('MISSING_DEPS: ' + ', '.join(missing), file=sys.stderr)
        for line in errors:
            print(line, file=sys.stderr)
        return 2
    print('OK', file=sys.stdout)
    return 0

if __name__=='__main__' and '--check-deps' in sys.argv[1:]:
    sys.exit(check_dependencies())

import json
import hashlib
import struct
import contextlib
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from rfdetr.config import RFDETRSeg2XLargeConfig
from rfdetr.models.lwdetr import build_model_from_config

_DEFAULT_MODEL_SPECS = {
    'koharu.safetensors': (
        186458372,
        '03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255',
    ),
    'roma.pt': (
        1095883548,
        '1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7',
    ),
}

def _load_model_spec(name):
    default_size, default_sha = _DEFAULT_MODEL_SPECS[name]
    manifest_path = Path(__file__).with_name('models_manifest.json')
    try:
        data = json.loads(manifest_path.read_text(encoding='utf-8'))
        entry = data.get('models', {}).get(name, {})
        return int(entry['size']), str(entry['sha256']).strip().lower()
    except Exception:
        return default_size, default_sha

WEIGHT_SIZE, WEIGHT_SHA = _load_model_spec('koharu.safetensors')
ROMA_WEIGHT_SIZE, ROMA_WEIGHT_SHA = _load_model_spec('roma.pt')
# loaded from models_manifest.json with built-in fallback

SIDE = 1920
TEXT, EFFECT, BUBBLE, PANEL = range(4)

def verify_file_integrity(path, expected_size, expected_sha256):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{p.name} 缺失或不存在: {p}")
    actual_size = p.stat().st_size
    if actual_size != expected_size:
        raise ValueError(f"{p.name} 文件大小不符（实际 {actual_size} 字节，预期 {expected_size} 字节）")
    digest = hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda: f.read(1048576), b''):
            digest.update(buf)
    actual_hex = digest.hexdigest().lower()
    expected_hex = expected_sha256.strip().lower()
    if actual_hex != expected_hex:
        raise ValueError(f"{p.name} SHA-256 校验失败（文件可能已损坏）")

def _mps_available():
    return hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()

def _resolve_device():
    if os.environ.get('MANGA_LAYOUT_FORCE_CPU') == '1':
        return 'cpu'
    if torch.cuda.is_available():
        return 'cuda'
    if _mps_available():
        return 'mps'
    return 'cpu'

def _release_cuda():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, 'mps') and _mps_available():
        torch.mps.empty_cache()

_KEEP_BOTH_OOM_DISABLED = False
_DEFAULT_KEEP_BOTH_MIN_FREE_GB = 10.0

def _should_keep_both_on_cuda():
    if _KEEP_BOTH_OOM_DISABLED or os.environ.get('MANGA_LAYOUT_FORCE_CPU') == '1':
        return False
    raw = os.environ.get('MANGA_LAYOUT_KEEP_BOTH_ON_CUDA')
    if raw is not None:
        val = raw.strip().lower()
        if val in ('0', 'false', 'no', 'off'):
            return False
        if val in ('1', 'true', 'yes', 'on'):
            return bool(torch.cuda.is_available())
    if not torch.cuda.is_available():
        return False
    min_free_gb = _DEFAULT_KEEP_BOTH_MIN_FREE_GB
    raw_min_gb = os.environ.get('MANGA_LAYOUT_KEEP_BOTH_MIN_FREE_GB')
    if raw_min_gb is not None and raw_min_gb.strip():
        try:
            parsed = float(raw_min_gb.strip())
            if parsed >= 0.0 and parsed == parsed and parsed != float('inf'):
                min_free_gb = parsed
        except ValueError:
            pass
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
        return free_bytes >= min_free_gb * (1024 ** 3)
    except Exception:
        return False

class Detector:
    def __init__(self, weights):
        verify_file_integrity(weights, WEIGHT_SIZE, WEIGHT_SHA)

        self.device = _resolve_device()
        self._on_device = self.device
        cfg = RFDETRSeg2XLargeConfig(resolution=SIDE,positional_encoding_size=160,
                                    num_classes=4,pretrain_weights=None)
        self.net = build_model_from_config(cfg)
        self.net.load_state_dict(load_file(str(weights)), strict=True)
        self.net.eval().to(self.device)

    def move_to(self, target):
        if self._on_device != target:
            self.net.to(target)
            self._on_device = target
            if target == 'cpu':
                _release_cuda()

    @torch.inference_mode()
    def detect(self, rgb):
        self.move_to(self.device)
        h,w=rgb.shape[:2]
        scale=SIDE/max(w,h)
        canvas=np.full((SIDE,SIDE,3),255,np.uint8)
        rw,rh=max(1,round(w*scale)),max(1,round(h*scale))
        canvas[:rh,:rw]=cv2.resize(rgb,(rw,rh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
        x=torch.from_numpy(canvas).to(self.device).float()/255
        x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(2,0,1).unsqueeze(0)
        with (torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()) if self.device == 'cuda' else contextlib.nullcontext()):
            out=self.net(x)
        del x
        scores,labels=out['pred_logits'][0].float().sigmoid().max(-1)
        masks=out['pred_masks'][0]
        if not torch.isfinite(scores).all() or not torch.isfinite(masks).all():
            del out, scores, labels, masks
            raise ValueError("nonfinite prediction")
        scores_cpu=scores.cpu().tolist()
        labels_cpu=labels.cpu().tolist()
        order=scores.argsort(descending=True).cpu().tolist()
        keep_indices=[i for i in order if labels_cpu[i]<4 and scores_cpu[i]>=(.35,.4,.4,.5)[labels_cpu[i]]]
        kept_masks=[(labels_cpu[i], masks[i].float().squeeze().cpu().numpy()) for i in keep_indices]
        del out, scores, labels, masks
        groups=[[] for _ in range(4)]
        for k, m in kept_masks:
            # Remap only the visible part of a top-left letterboxed page.
            factor=m.shape[0]/max(h,w)
            mask=cv2.warpAffine(m,np.float32([[factor,0,(factor-1)/2],[0,factor,(factor-1)/2]]),
                                (w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)>0
            if not mask.any():
                continue
            # Text and effect fragments are combined by pixel union downstream.
            if k in (BUBBLE,PANEL) and any(
                    np.count_nonzero(mask & old)>.72*np.count_nonzero(mask | old)
                    for old in groups[k]):
                continue
            groups[k].append(mask)
        return groups

def grow(m,n):
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*n+1,2*n+1))
    return cv2.dilate(m.astype(np.uint8),k)>0

def _extract_bubble_rooms(bubbles, r):
    # Ignore the narrow rim shared by both pages. Split touching balloons
    # at narrow necks before selecting the chamber containing each glyph.
    if not bubbles:
        return None, []
    rim = np.zeros_like(bubbles[0], dtype=bool)
    rooms = []
    for room in bubbles:
        core = ~grow(~room, r)
        rim |= room & ~core
        _, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
        for j in range(1, len(stats)):
            if stats[j, 4] >= r * r * 8:
                rooms.append(labels == j)
    return rim, rooms


def _is_plain_paper_room(room, top_gray, base_gray, glyph_union):
    bg = room & ~glyph_union
    if np.count_nonzero(bg) < 32:
        bg = room
    vals = top_gray[bg]
    if vals.size < 16:
        return False
    med = float(np.median(vals))
    if med < 210.0:
        return False
    plain_ratio = float(np.mean(np.abs(vals.astype(np.float32) - med) <= 16.0))
    if plain_ratio < 0.90:
        return False
    diff = cv2.absdiff(base_gray, top_gray)
    shared_dark = room & (base_gray < 110) & (top_gray < 110) & (diff < 28)
    return np.count_nonzero(shared_dark & ~glyph_union) < max(24, int(np.count_nonzero(room) * 0.02))


def _collect_changed_regions(raw, translated, rooms, base_gray, top_gray, r):
    h, w = base_gray.shape[:2]
    a, b = base_gray, top_gray
    diff = cv2.absdiff(a, b)
    kernel = np.ones((3, 3), np.uint8)
    # Demand an unmatched stroke, tolerating a one-pixel geometric offset.
    ink = ((a < 110) & (cv2.erode(b, kernel) > 150)) | ((b < 110) & (cv2.erode(a, kernel) > 150))
    strong = ink & (diff > 95)
    edge = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, kernel)
    edge_hi = (edge > 55) & (diff > 35)
    text = np.zeros((h, w), bool)
    cover = np.zeros((h, w), bool)
    active_plain_rooms = np.zeros((h, w), bool)
    active_rooms_mask = np.zeros((h, w), bool)
    changed_glyph_union = np.zeros((h, w), bool)
    active_room_indices = set()
    for group in (raw, translated):
        for kind in (TEXT, EFFECT):
            for glyph in group[kind]:
                n = glyph.sum()
                owner_idx = max(
                    range(len(rooms)),
                    key=lambda idx: np.count_nonzero(glyph & rooms[idx]),
                    default=None,
                )
                owner = rooms[owner_idx] if owner_idx is not None else None
                inside = owner is not None and np.count_nonzero(glyph & owner) >= 0.5 * n
                nearby = grow(glyph, r)
                # Preserve unchanged effects and accept short dialogue labelled as SFX.
                if np.count_nonzero(strong & nearby) < max(3, n * (0.012 if inside or kind == TEXT else 0.06)):
                    continue
                text |= nearby
                changed_glyph_union |= nearby
                # A stroke's contrasting outline may be wider than the ink.
                outline = edge_hi & nearby
                if inside:
                    active_room_indices.add(owner_idx)
                    patch = grow(glyph | outline, r + 1) & (owner | glyph)
                    cover |= patch
                else:
                    cover |= grow(glyph | outline, r + 1)
    for idx in active_room_indices:
        room = rooms[idx]
        active_rooms_mask |= room
        text |= room
        if _is_plain_paper_room(room, top_gray, base_gray, changed_glyph_union):
            cover |= room
            active_plain_rooms |= room
        else:
            room_changed = room & ((diff > 18) | ((a < 225) & (b > 200)) | ((b < 225) & (a > 200)))
            cover |= grow(room_changed, max(2, r // 2 + 1)) & room
    if cover.any():
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        cover = cv2.morphologyEx(cover.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0
    return cover, text, active_plain_rooms, active_rooms_mask


def _protect_external_lineart(cover, active_plain_rooms, base_gray, top_gray):
    # Protect shared outlines. Do not make the actual changed strokes translucent.
    diff = cv2.absdiff(base_gray, top_gray)
    shared = (base_gray < 110) & (top_gray < 110) & (diff < 28)
    outside_shared = shared & ~cover
    if outside_shared.any():
        n_lbl, s_labels = cv2.connectedComponents(shared.astype(np.uint8), connectivity=8)
        keep_lbl = np.unique(s_labels[outside_shared])
        keep_mask = np.zeros(n_lbl, bool)
        keep_mask[keep_lbl] = True
        keep_mask[0] = False
        return keep_mask[s_labels] & ~active_plain_rooms
    return np.zeros_like(shared)


def _merge_changed_prior(cover, text, active_rooms_mask, rim, prior, base_gray, top_gray, r):
    # True dual-model complement: recover non-bubble text regions detected by upstream
    # CTD (`prior`) even when RF-DETR completely missed them (e.g. handwritten boxes,
    # phone screens), using the exact same ink-change verification as RF-DETR glyphs
    # so unchanged SFX / background art are never touched.
    prior_bin = (prior >= 128) & ~active_rooms_mask & ~rim
    if not prior_bin.any():
        return cover, text
    diff = cv2.absdiff(base_gray, top_gray)
    kernel = np.ones((3, 3), np.uint8)
    ink = ((base_gray < 110) & (cv2.erode(top_gray, kernel) > 150)) | (
        (top_gray < 110) & (cv2.erode(base_gray, kernel) > 150)
    )
    strong = ink & (diff > 95)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(prior_bin.astype(np.uint8), connectivity=8)
    recovered = np.zeros_like(cover)
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 24:
            continue
        x, y, rw, rh = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
        )
        sub_comp = labels[y:y + rh, x:x + rw] == i
        sub_strong = strong[y:y + rh, x:x + rw]
        if np.count_nonzero(sub_strong & sub_comp) >= max(3, area * 0.012):
            recovered[y:y + rh, x:x + rw] |= sub_comp
    if recovered.any():
        pad = grow(recovered, r + 1) & ~active_rooms_mask & ~rim
        cover = cover | pad
        text = text | pad
    return cover, text


def compose(base, top, raw, translated, prior):
    h, w = base.shape[:2]
    r = max(2, min(9, round(min(h, w) / 430)))
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    top_gray = cv2.cvtColor(top, cv2.COLOR_RGB2GRAY)
    bubbles = raw[BUBBLE] + translated[BUBBLE]
    rim, rooms = _extract_bubble_rooms(bubbles, r)
    if rim is None:
        rim = np.zeros((h, w), bool)
    cover, text, active_plain_rooms, active_rooms_mask = _collect_changed_regions(
        raw, translated, rooms, base_gray, top_gray, r
    )
    cover, text = _merge_changed_prior(
        cover, text, active_rooms_mask, rim, prior, base_gray, top_gray, r
    )
    protected_shared = _protect_external_lineart(
        cover, active_plain_rooms, base_gray, top_gray
    )
    result = np.zeros((h, w), np.uint8) if cover.any() else prior.copy()
    result[cover & ~protected_shared] = 255
    result[protected_shared | (rim & ~text)] = 0
    return result, text.astype(np.uint8) * 255

def _resolve_model_path(root, env_key, filename):
    env_val = os.environ.get(env_key, '').strip()
    if env_val:
        return Path(env_val)
    models_dir = os.environ.get('MANGA_MODELS_DIR', '').strip()
    if models_dir:
        return Path(models_dir) / filename
    return root / 'models' / filename

_ROMA=None
_ROMA_DEVICE='cpu'
def load_roma(root):
    global _ROMA
    if _ROMA is None:
        from unittest.mock import patch
        lib=root/'scripts/vision'
        sys.path.insert(0,str(lib/'roma/src'))
        from romav2 import RoMaV2
        path=_resolve_model_path(root, 'MANGA_ROMA_WEIGHTS', 'roma.pt')
        verify_file_integrity(path, ROMA_WEIGHT_SIZE, ROMA_WEIGHT_SHA)
        hub_load=torch.hub.load
        def local_backbone(*args,**kw):
            return hub_load(str(lib/'dino'),'dinov3_vitl16',source='local',pretrained=False)
        with patch.object(torch.hub,'load',local_backbone),patch.object(torch.hub,'load_state_dict_from_url',
                lambda *a,**kw:torch.load(path,map_location='cpu',weights_only=True)):
            _ROMA=RoMaV2(RoMaV2.Cfg(setting="base")).eval()
    return _ROMA

def _build_atomic_text_regions(raw, h, w):
    # Bubbles and text blocks must move as indivisible units during per-panel
    # refinement so noisy RF-DETR panel masks never slice through glyphs.
    union = np.zeros((h, w), dtype=np.uint8)
    for kind in (BUBBLE, TEXT, EFFECT):
        for m in raw[kind]:
            union[m] = 1
    if not union.any():
        return []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    union = cv2.dilate(union, k)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
    regions = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 32:
            continue
        x, y, rw, rh = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
        )
        regions.append((y, y + rh, x, x + rw, labels[y:y + rh, x:x + rw] == i, area))
    return regions


def _solidify_panel_mask(panel, atomic_regions):
    # Fill noisy internal holes in RF-DETR panel masks, then align boundaries to
    # indivisible bubble/text regions so glyphs are never torn in half.
    u8 = panel.astype(np.uint8)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, close_k)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(u8)
    if contours:
        cv2.drawContours(solid, contours, -1, 1, thickness=cv2.FILLED)
    paste = solid > 0
    for y0, y1, x0, x1, sub_mask, area in atomic_regions:
        sub_paste = paste[y0:y1, x0:x1]
        overlap = int(np.count_nonzero(sub_paste & sub_mask))
        if overlap == 0:
            continue
        if overlap >= area * 0.55:
            sub_paste[sub_mask] = True
        else:
            sub_paste[sub_mask] = False
    return paste


@torch.inference_mode()
def refine(base,top,raw,root,detector=None):
    global _KEEP_BOTH_OOM_DISABLED, _ROMA_DEVICE
    h,w=base.shape[:2]
    target_device = _resolve_device()
    use_cuda = target_device == 'cuda'
    use_gpu = target_device in ('cuda', 'mps')
    keep_both = use_cuda and _should_keep_both_on_cuda()
    if not keep_both and detector is not None and detector.device in ('cuda', 'mps'):
        detector.move_to('cpu')
    model=load_roma(root)
    try:
        if use_cuda:
            torch.set_float32_matmul_precision("highest")
        def _run_match():
            global _ROMA_DEVICE
            if _ROMA_DEVICE != target_device:
                model.to(target_device)
                _ROMA_DEVICE = target_device
            with (torch.autocast('cuda', dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()) if target_device == 'cuda' else contextlib.nullcontext()):
                return model.match(base.copy(),top.copy())
        try:
            pred=_run_match()
        except torch.cuda.OutOfMemoryError:
            if not keep_both:
                raise
            _KEEP_BOTH_OOM_DISABLED = True
            keep_both = False
            if detector is not None and detector.device == 'cuda':
                detector.move_to('cpu')
            _release_cuda()
            pred=_run_match()
        except RuntimeError as _exc:
            if target_device != 'mps' or ('out of memory' not in str(_exc).lower() and 'mps' not in str(_exc).lower()):
                raise
            if detector is not None and detector.device == 'mps':
                detector.move_to('cpu')
            model.to('cpu')
            _ROMA_DEVICE = 'cpu'
            _release_cuda()
            target_device = 'cpu'
            pred=_run_match()
        warp=pred['warp_AB'].float().cpu().numpy().squeeze()
        confidence=pred['overlap_AB'].float().cpu().numpy().squeeze()
        del pred
    finally:
        if use_gpu and not keep_both:
            model.to('cpu')
            _ROMA_DEVICE = 'cpu'
            _release_cuda()
    if warp.ndim!=3 or warp.shape[-1]!=2 or confidence.shape!=warp.shape[:2]:
        raise ValueError('unexpected RoMa shape')
    # Exclude lettering. A coherent residual translation per panel preserves strokes.
    ph,pw=confidence.shape
    y,x=np.mgrid[:ph,:pw]
    dx=((warp[:,:,0]+1)*.5-(x+.5)/pw)*w
    dy=((warp[:,:,1]+1)*.5-(y+.5)/ph)*h
    valid=(confidence>.65)&(np.hypot(dx,dy)<min(w,h)*.025)
    for glyph in raw[TEXT]+raw[EFFECT]:
        valid&=~cv2.resize(glyph.astype(np.uint8),(pw,ph)).astype(bool)
    a=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY)
    b=cv2.cvtColor(top,cv2.COLOR_RGB2GRAY)
    result=top.copy()
    panels = raw[PANEL]
    atomic_regions = _build_atomic_text_regions(raw, h, w) if panels else []
    for panel in panels or [np.ones((h,w),bool)]:
        paste_mask = _solidify_panel_mask(panel, atomic_regions) if panels else panel
        sel=valid & (cv2.resize(paste_mask.astype(np.uint8),(pw,ph))>0)
        if sel.sum()<128: continue
        tx,ty=np.median(dx[sel]),np.median(dy[sel])
        if np.hypot(tx,ty)<.4: continue
        matrix=np.float32([[1,0,-tx],[0,1,-ty]])
        candidate=cv2.warpAffine(top,matrix,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        keep=paste_mask & (cv2.resize(valid.astype(np.uint8),(w,h))>0)
        err=cv2.absdiff(a,b)[keep]
        alt=cv2.absdiff(a,cv2.cvtColor(candidate,cv2.COLOR_RGB2GRAY))[keep]
        if err.size and alt.mean()+.25<err.mean():
            result[paste_mask]=candidate[paste_mask]
    return result

def read_bytes(stream,n):
    data=stream.read(n)
    if len(data)!=n:
        raise EOFError()
    return data

def serve(root,reader,writer):
    detector=Detector(_resolve_model_path(root, 'MANGA_KOHARU_WEIGHTS', 'koharu.safetensors'))
    while True:
        header=reader.read(12)
        if not header: return
        w,h,flags=struct.unpack('<III',header)
        if min(w,h)<1 or w*h>100_000_000: raise ValueError('invalid geometry')
        def receive(channels):
            return np.frombuffer(read_bytes(reader,w*h*channels),np.uint8).reshape(h,w,channels)
        base,top,prior=receive(3),receive(3),receive(1)[:,:,0]
        raw=detector.detect(base)
        if flags&1:
            top=refine(base,top,raw,root,detector=detector)
        translated=detector.detect(top)
        mask,text=compose(base,top,raw,translated,prior)
        writer.write(struct.pack('<4sIII',b'KHL1',int(detector.device=='cuda'),sum(map(len,raw)),sum(map(len,translated))))
        for a in (top,mask,text): writer.write(a.tobytes())
        writer.flush()
        del base,top,prior,raw,translated,mask,text
        if detector.device in ('cuda', 'mps') and not _should_keep_both_on_cuda():
            detector.move_to('cpu')
        elif detector.device not in ('cuda', 'mps'):
            _release_cuda()

if __name__=='__main__':
    with contextlib.redirect_stdout(sys.stderr):
        serve(Path(__file__).resolve().parents[1],sys.stdin.buffer,sys.__stdout__.buffer)

