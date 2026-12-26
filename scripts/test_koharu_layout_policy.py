import contextlib
import importlib.util
import io
import os
import struct
import sys
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


def _ensure_stub_deps():
    """Install lightweight stubs only for heavy optional deps absent from this Python."""
    if importlib.util.find_spec('cv2') is None and 'cv2' not in sys.modules:
        cv2_mod = types.ModuleType('cv2')
        cv2_mod.COLOR_RGB2GRAY = 0
        cv2_mod.INTER_NEAREST = 0
        cv2_mod.INTER_CUBIC = 2
        cv2_mod.INTER_AREA = 3
        cv2_mod.BORDER_REPLICATE = 1
        cv2_mod.cvtColor = lambda img, _code: img[:, :, 0] if img.ndim == 3 else img
        cv2_mod.resize = lambda img, size, **_kw: img[:size[1], :size[0]]
        sys.modules['cv2'] = cv2_mod

    if importlib.util.find_spec('torch') is None and 'torch' not in sys.modules:
        torch_mod = types.ModuleType('torch')

        class _CudaOutOfMemoryError(RuntimeError):
            pass

        cuda_mod = types.ModuleType('torch.cuda')
        cuda_mod.OutOfMemoryError = _CudaOutOfMemoryError
        cuda_mod.is_available = lambda: False
        cuda_mod.is_bf16_supported = lambda: False
        cuda_mod.empty_cache = lambda: None
        cuda_mod.mem_get_info = lambda: (0, 0)

        backends_mod = types.ModuleType('torch.backends')
        mps_backend = types.ModuleType('torch.backends.mps')
        mps_backend.is_available = lambda: False
        backends_mod.mps = mps_backend

        nn_mod = types.ModuleType('torch.nn')
        nn_f_mod = types.ModuleType('torch.nn.functional')
        nn_mod.functional = nn_f_mod

        def _inference_mode(fn=None):
            if fn is None:
                return lambda f: f
            return fn

        class _FakeDevice:
            def __init__(self, spec):
                self.type = str(spec).split(':', 1)[0]

            def __eq__(self, other):
                return isinstance(other, _FakeDevice) and self.type == other.type

        torch_mod.device = _FakeDevice
        torch_mod.cuda = cuda_mod
        torch_mod.backends = backends_mod
        torch_mod.nn = nn_mod
        torch_mod.bfloat16 = 'bfloat16'
        torch_mod.inference_mode = _inference_mode
        torch_mod.set_float32_matmul_precision = lambda _p: None
        torch_mod.autocast = lambda *_a, **_kw: contextlib.nullcontext()

        sys.modules['torch'] = torch_mod
        sys.modules['torch.cuda'] = cuda_mod
        sys.modules['torch.backends'] = backends_mod
        sys.modules['torch.backends.mps'] = mps_backend
        sys.modules['torch.nn'] = nn_mod
        sys.modules['torch.nn.functional'] = nn_f_mod

    if importlib.util.find_spec('safetensors') is None and 'safetensors' not in sys.modules:
        st_mod = types.ModuleType('safetensors')
        st_torch = types.ModuleType('safetensors.torch')
        st_torch.load_file = lambda _p: {}
        st_mod.torch = st_torch
        sys.modules['safetensors'] = st_mod
        sys.modules['safetensors.torch'] = st_torch

    if importlib.util.find_spec('rfdetr') is None and 'rfdetr' not in sys.modules:
        rf_mod = types.ModuleType('rfdetr')
        rf_cfg = types.ModuleType('rfdetr.config')
        rf_models = types.ModuleType('rfdetr.models')
        rf_lwdetr = types.ModuleType('rfdetr.models.lwdetr')
        rf_cfg.RFDETRSeg2XLargeConfig = lambda **_kw: object()
        rf_lwdetr.build_model_from_config = lambda _cfg: object()
        sys.modules['rfdetr'] = rf_mod
        sys.modules['rfdetr.config'] = rf_cfg
        sys.modules['rfdetr.models'] = rf_models
        sys.modules['rfdetr.models.lwdetr'] = rf_lwdetr


_ensure_stub_deps()

import numpy as np  # noqa: E402
import koharu_layout as kl  # noqa: E402

GIB = 1024 ** 3


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float32)

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeDetector:
    def __init__(self, device='cuda'):
        self.device = device
        self.moves = []

    def move_to(self, target):
        self.moves.append(target)

    def detect(self, _rgb):
        return [[], [], [], []]


class _FakeRoMa:
    def __init__(self, fail_first_oom=False):
        self.devices = []
        self.match_calls = 0
        self._fail_first_oom = fail_first_oom

    def to(self, target):
        self.devices.append(target)
        return self

    def match(self, base, _top):
        self.match_calls += 1
        if self._fail_first_oom and self.match_calls == 1:
            raise kl.torch.cuda.OutOfMemoryError('CUDA out of memory')
        h, w = base.shape[:2]
        return {
            'warp_AB': _FakeTensor(np.zeros((1, h, w, 2), dtype=np.float32)),
            'overlap_AB': _FakeTensor(np.zeros((1, h, w), dtype=np.float32)),
        }


class KeepBothOnCudaPolicyTests(unittest.TestCase):
    def setUp(self):
        self._orig_oom_disabled = kl._KEEP_BOTH_OOM_DISABLED
        self._orig_roma_device = kl._ROMA_DEVICE
        kl._KEEP_BOTH_OOM_DISABLED = False
        kl._ROMA_DEVICE = 'cpu'
        self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        for key in (
            'MANGA_LAYOUT_KEEP_BOTH_ON_CUDA',
            'MANGA_LAYOUT_KEEP_BOTH_MIN_FREE_GB',
            'MANGA_LAYOUT_FORCE_CPU',
        ):
            os.environ.pop(key, None)

    def tearDown(self):
        self._env_patch.stop()
        kl._KEEP_BOTH_OOM_DISABLED = self._orig_oom_disabled
        kl._ROMA_DEVICE = self._orig_roma_device

    def test_legacy_keep_both_global_removed(self):
        self.assertFalse(hasattr(kl, '_KEEP_BOTH_ON_CUDA'))

    def test_env_truthy_values_enable_when_cuda_available(self):
        for val in ('1', 'true', 'TRUE', 'Yes', 'on', '  On  '):
            os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = val
            with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
                 mock.patch.object(kl.torch.cuda, 'mem_get_info', side_effect=AssertionError('should not query VRAM')):
                self.assertTrue(kl._should_keep_both_on_cuda(), f'expected True for {val!r}')

    def test_env_truthy_respects_cuda_unavailable_and_force_cpu(self):
        os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = '1'
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=False):
            self.assertFalse(kl._should_keep_both_on_cuda())

        os.environ['MANGA_LAYOUT_FORCE_CPU'] = '1'
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True):
            self.assertFalse(kl._should_keep_both_on_cuda())

    def test_env_falsy_values_always_disable(self):
        for val in ('0', 'false', 'FALSE', 'No', 'off', '  Off '):
            os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = val
            with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
                 mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(24 * GIB, 24 * GIB)):
                self.assertFalse(kl._should_keep_both_on_cuda(), f'expected False for {val!r}')

    def test_oom_disabled_flag_overrides_env_and_vram(self):
        kl._KEEP_BOTH_OOM_DISABLED = True
        os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = '1'
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(24 * GIB, 24 * GIB)):
            self.assertFalse(kl._should_keep_both_on_cuda())

        os.environ.pop('MANGA_LAYOUT_KEEP_BOTH_ON_CUDA', None)
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(24 * GIB, 24 * GIB)):
            self.assertFalse(kl._should_keep_both_on_cuda())

    def test_vram_threshold_default_and_override(self):
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True):
            with mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(10 * GIB, 16 * GIB)):
                self.assertTrue(kl._should_keep_both_on_cuda())
            with mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(10 * GIB - 1, 16 * GIB)):
                self.assertFalse(kl._should_keep_both_on_cuda())

            os.environ['MANGA_LAYOUT_KEEP_BOTH_MIN_FREE_GB'] = '6.5'
            with mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(int(6.5 * GIB), 12 * GIB)):
                self.assertTrue(kl._should_keep_both_on_cuda())
            with mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(6 * GIB, 12 * GIB)):
                self.assertFalse(kl._should_keep_both_on_cuda())

            os.environ['MANGA_LAYOUT_KEEP_BOTH_MIN_FREE_GB'] = 'invalid'
            with mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(9 * GIB, 12 * GIB)):
                self.assertFalse(kl._should_keep_both_on_cuda())

    def test_vram_query_exception_falls_back_false(self):
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(kl.torch.cuda, 'mem_get_info', side_effect=RuntimeError('cuda driver error')):
            self.assertFalse(kl._should_keep_both_on_cuda())

    def test_refine_cuda_oom_triggers_downgrade_and_retry(self):
        os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = '1'
        detector = _FakeDetector(device='cuda')
        roma = _FakeRoMa(fail_first_oom=True)
        base = np.zeros((4, 4, 3), dtype=np.uint8)
        top = np.zeros((4, 4, 3), dtype=np.uint8)
        raw = [[], [], [], []]

        with mock.patch.object(kl, 'load_roma', return_value=roma), \
             mock.patch.object(kl, '_resolve_device', return_value='cuda'), \
             mock.patch.object(kl, '_release_cuda') as release_mock, \
             mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(kl.torch.cuda, 'is_bf16_supported', return_value=False), \
             mock.patch.object(kl.torch, 'set_float32_matmul_precision'), \
             mock.patch.object(kl.torch, 'autocast', return_value=contextlib.nullcontext()):
            out = kl.refine(base, top, raw, Path('.'), detector=detector)

        self.assertEqual(out.shape, top.shape)
        self.assertTrue(kl._KEEP_BOTH_OOM_DISABLED)
        self.assertEqual(roma.match_calls, 2)
        self.assertEqual(detector.moves, ['cpu'])
        self.assertEqual(kl._ROMA_DEVICE, 'cpu')
        self.assertGreaterEqual(release_mock.call_count, 2)
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True):
            self.assertFalse(kl._should_keep_both_on_cuda())

    def test_refine_load_roma_cuda_oom_triggers_downgrade_and_retry(self):
        os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = '1'
        detector = _FakeDetector(device='cuda')
        roma = _FakeRoMa(fail_first_oom=False)
        base = np.zeros((4, 4, 3), dtype=np.uint8)
        top = np.zeros((4, 4, 3), dtype=np.uint8)
        raw = [[], [], [], []]

        with mock.patch.object(
            kl,
            'load_roma',
            side_effect=[kl.torch.cuda.OutOfMemoryError('CUDA out of memory'), roma],
        ) as load_mock, \
             mock.patch.object(kl, '_resolve_device', return_value='cuda'), \
             mock.patch.object(kl, '_release_cuda') as release_mock, \
             mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(kl.torch.cuda, 'is_bf16_supported', return_value=False), \
             mock.patch.object(kl.torch, 'set_float32_matmul_precision'), \
             mock.patch.object(kl.torch, 'autocast', return_value=contextlib.nullcontext()):
            out = kl.refine(base, top, raw, Path('.'), detector=detector)

        self.assertEqual(out.shape, top.shape)
        self.assertTrue(kl._KEEP_BOTH_OOM_DISABLED)
        self.assertEqual(load_mock.call_count, 2)
        self.assertEqual(roma.match_calls, 1)
        self.assertEqual(detector.moves, ['cpu'])
        self.assertEqual(kl._ROMA_DEVICE, 'cpu')
        self.assertGreaterEqual(release_mock.call_count, 2)

    def test_refine_keeps_both_on_cuda_when_no_oom(self):
        os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = '1'
        detector = _FakeDetector(device='cuda')
        roma = _FakeRoMa(fail_first_oom=False)
        base = np.zeros((4, 4, 3), dtype=np.uint8)
        top = np.zeros((4, 4, 3), dtype=np.uint8)
        raw = [[], [], [], []]

        with mock.patch.object(kl, 'load_roma', return_value=roma), \
             mock.patch.object(kl, '_resolve_device', return_value='cuda'), \
             mock.patch.object(kl, '_release_cuda') as release_mock, \
             mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(kl.torch.cuda, 'is_bf16_supported', return_value=False), \
             mock.patch.object(kl.torch, 'set_float32_matmul_precision'), \
             mock.patch.object(kl.torch, 'autocast', return_value=contextlib.nullcontext()):
            kl.refine(base, top, raw, Path('.'), detector=detector)

        self.assertFalse(kl._KEEP_BOTH_OOM_DISABLED)
        self.assertEqual(detector.moves, [])
        self.assertEqual(kl._ROMA_DEVICE, 'cuda')
        self.assertEqual(release_mock.call_count, 0)

    def test_serve_end_of_page_unload_respects_keep_both_policy(self):
        def _run_one_page(device, keep_both_env):
            if keep_both_env is None:
                os.environ.pop('MANGA_LAYOUT_KEEP_BOTH_ON_CUDA', None)
            else:
                os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = keep_both_env
            w, h, flags = 2, 2, 0
            payload = (
                struct.pack('<III', w, h, flags)
                + bytes(w * h * 3)
                + bytes(w * h * 3)
                + bytes(w * h)
            )
            reader = io.BytesIO(payload)
            writer = io.BytesIO()
            detector = _FakeDetector(device=device)
            zero_mask = np.zeros((h, w), dtype=np.uint8)
            with mock.patch.object(kl, 'Detector', return_value=detector), \
                 mock.patch.object(kl, 'compose', return_value=(zero_mask, zero_mask)), \
                 mock.patch.object(kl.torch.cuda, 'is_available', return_value=(device == 'cuda')):
                kl.serve(Path('.'), reader, writer)
            return detector.moves

        self.assertEqual(_run_one_page('cuda', '1'), [])
        self.assertEqual(_run_one_page('cuda', '0'), ['cpu'])
        self.assertEqual(_run_one_page('mps', '1'), ['cpu'])

    def test_set_roma_device_syncs_loaded_romav2_modules(self):
        mps_dev = kl.torch.device('mps')
        root_mod = types.ModuleType('romav2')
        root_mod.device = mps_dev
        sub_mod = types.ModuleType('romav2.matcher')
        sub_mod.device = mps_dev
        str_mod = types.ModuleType('romav2.non_device')
        str_mod.device = 'mps'
        other_mod = types.ModuleType('unrelated_pkg')
        other_mod.device = mps_dev

        with mock.patch.dict(sys.modules, {
            'romav2': root_mod,
            'romav2.matcher': sub_mod,
            'romav2.non_device': str_mod,
            'unrelated_pkg': other_mod,
        }):
            kl._set_roma_device('cpu')

        self.assertEqual(root_mod.device, kl.torch.device('cpu'))
        self.assertEqual(sub_mod.device, kl.torch.device('cpu'))
        self.assertEqual(str_mod.device, 'mps')
        self.assertEqual(other_mod.device, mps_dev)

    def test_romav2_device_module_respects_force_cpu(self):
        device_py = _SCRIPTS_DIR / 'vision' / 'roma' / 'src' / 'romav2' / 'device.py'
        spec = importlib.util.spec_from_file_location('_test_romav2_device', device_py)

        def _eval_device(force_cpu, cuda_ok, mps_ok):
            if force_cpu is None:
                os.environ.pop('MANGA_LAYOUT_FORCE_CPU', None)
            else:
                os.environ['MANGA_LAYOUT_FORCE_CPU'] = force_cpu
            mod = importlib.util.module_from_spec(spec)
            with mock.patch.object(kl.torch.cuda, 'is_available', return_value=cuda_ok), \
                 mock.patch.object(kl.torch.backends.mps, 'is_available', return_value=mps_ok):
                spec.loader.exec_module(mod)
            return mod.device

        self.assertEqual(_eval_device('1', True, True), kl.torch.device('cpu'))
        self.assertEqual(_eval_device(None, False, True), kl.torch.device('mps'))

    def test_serve_reports_mps_as_gpu(self):
        w, h, flags = 2, 2, 0
        payload = struct.pack('<III', w, h, flags) + bytes(w * h * 7)
        writer = io.BytesIO()
        detector = _FakeDetector(device='mps')
        zero_mask = np.zeros((h, w), dtype=np.uint8)
        with mock.patch.object(kl, 'Detector', return_value=detector), \
             mock.patch.object(kl, 'compose', return_value=(zero_mask, zero_mask)):
            kl.serve(Path('.'), io.BytesIO(payload), writer)
        magic, gpu_flag, _c0, _c1 = struct.unpack('<4sIII', writer.getvalue()[:16])
        self.assertEqual(magic, b'KHL1')
        self.assertEqual(gpu_flag, 1)


@unittest.skipUnless(hasattr(kl.cv2, 'findContours'), 'requires real OpenCV')
class ComposeGeometryTests(unittest.TestCase):
    def _make_bordered_bubble_pair(self, h=200, w=200):
        base = np.full((h, w, 3), 240, dtype=np.uint8)
        top = np.full((h, w, 3), 240, dtype=np.uint8)
        # Draw a solid dark oval bubble outline shared by both base and top.
        for img in (base, top):
            kl.cv2.ellipse(img, (100, 100), (50, 75), 0, 0, 360, (255, 255, 255), -1)
            kl.cv2.ellipse(img, (100, 100), (50, 75), 0, 0, 360, (20, 20, 20), 4)
        bmask = np.zeros((h, w), dtype=np.uint8)
        kl.cv2.ellipse(bmask, (100, 100), (50, 75), 0, 0, 360, 1, -1)
        return base, top, bmask > 0

    def test_bubble_hole_fill_merge_and_nested_filter(self):
        h, w = 200, 200
        b1 = np.zeros((h, w), dtype=bool)
        b1[30:170, 50:150] = True
        b1[85:115, 90:110] = False  # internal hole (e.g. hollow heart / wavy line)
        b2 = np.zeros((h, w), dtype=bool)
        b2[26:168, 52:152] = True  # slightly shifted top bubble of same balloon
        tiny_heart = np.zeros((h, w), dtype=bool)
        tiny_heart[130:150, 90:110] = True  # nested tiny false bubble (<1/6 area)

        merged = kl._solidify_and_merge_bubbles([b1, tiny_heart], [b2])
        self.assertEqual(len(merged), 1)
        self.assertTrue(merged[0][0][100, 100])  # hole filled

    def test_plain_paper_room_accepts_dense_bold_text_and_rejects_screentone(self):
        h, w = 160, 120
        core = np.zeros((h, w), dtype=bool)
        core[20:140, 20:100] = True
        bbox = kl._mask_bbox(core)
        # White bubble with dense bold black strokes + anti-aliased gray halo (undetected glyphs)
        base_g = np.full((h, w), 255, dtype=np.uint8)
        top_g = np.full((h, w), 255, dtype=np.uint8)
        for y in range(30, 130, 18):
            kl.cv2.line(top_g, (28, y), (92, y), 20, 6, kl.cv2.LINE_AA)
            kl.cv2.line(base_g, (32, y + 4), (88, y + 4), 20, 4, kl.cv2.LINE_AA)
        self.assertTrue(kl._is_plain_paper_room(core, bbox, top_g, base_g))

        # Screentone gray bubble must be rejected
        tone_g = np.full((h, w), 180, dtype=np.uint8)
        tone_g[::2, ::2] = 225
        self.assertFalse(kl._is_plain_paper_room(core, bbox, tone_g, tone_g))

    def test_plain_bubble_expands_to_inner_border_without_eating_outline(self):
        base, top, bmask = self._make_bordered_bubble_pair()
        # Center JP text replaced by CN text, PLUS a JP stroke right next to inner top-left border
        kl.cv2.rectangle(base, (88, 70), (112, 115), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (86, 80), (114, 125), (15, 15, 15), -1)
        kl.cv2.rectangle(base, (58, 92), (64, 108), (15, 15, 15), -1)  # rim-adjacent JP leftover

        glyph = np.zeros((200, 200), dtype=bool)
        glyph[70:115, 88:112] = True
        raw = [[], [glyph], [bmask], []]
        translated = [[], [], [bmask], []]
        prior = np.zeros((200, 200), dtype=np.uint8)

        mask, _text = kl.compose(base, top, raw, translated, prior)
        # Rim-adjacent JP leftover must be covered
        self.assertTrue((mask[92:108, 58:64] == 255).all())
        # Shared outer bubble border on left/right must remain protected (0)
        self.assertEqual(int(mask[100, 50]), 0)
        self.assertEqual(int(mask[100, 150]), 0)

    def test_ctd_prior_activates_bubble_missed_by_rfdetr(self):
        base, top, bmask = self._make_bordered_bubble_pair()
        # Top half changed text detected ONLY by CTD prior; bottom half has leftover JP stroke
        kl.cv2.rectangle(base, (88, 55), (112, 85), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (90, 58), (110, 82), (255, 255, 255), -1)
        kl.cv2.rectangle(base, (92, 140), (108, 158), (15, 15, 15), -1)

        raw = [[], [], [bmask], []]  # RF-DETR missed all glyphs
        translated = [[], [], [bmask], []]
        prior = np.zeros((200, 200), dtype=np.uint8)
        prior[52:88, 85:115] = 255  # CTD caught only top half

        mask, _text = kl.compose(base, top, raw, translated, prior)
        # Entire bubble should activate via CTD linkage and cover bottom JP stroke too
        self.assertTrue((mask[140:158, 92:108] == 255).all())

    def test_protruding_stroke_traced_without_tracing_shifted_border(self):
        base, top, bmask = self._make_bordered_bubble_pair()
        # Bold JP horizontal bar protruding past left border into light background, erased in top
        kl.cv2.rectangle(base, (34, 96), (95, 104), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (34, 96), (48, 104), (240, 240, 240), -1)
        kl.cv2.rectangle(top, (54, 96), (95, 104), (255, 255, 255), -1)
        # RF-DETR glyph slightly tighter than actual ink tip (stops at x=37 instead of 34)
        glyph = np.zeros((200, 200), dtype=bool)
        glyph[97:103, 37:95] = True

        raw = [[], [glyph], [bmask], []]
        translated = [[], [], [bmask], []]
        prior = np.zeros((200, 200), dtype=np.uint8)

        mask, _text = kl.compose(base, top, raw, translated, prior)
        # Protruding tip at x=34..37 must be traced and covered (no hollow < shell)
        self.assertTrue((mask[97:103, 34:46] == 255).all())
        # Unchanged background far from stroke stays untouched
        self.assertEqual(int(mask[60, 35]), 0)

    def test_shifted_unchanged_art_blocks_false_ctd_but_keeps_real_text(self):
        h, w = 180, 180
        base = np.full((h, w, 3), 245, dtype=np.uint8)
        top = np.full((h, w, 3), 245, dtype=np.uint8)
        # Region 1 (top-left): curved eyelash artwork shifted by (-6, -5) in top (version diff)
        kl.cv2.ellipse(base, (55, 55), (26, 10), -15, 190, 350, (15, 15, 15), 5)
        kl.cv2.ellipse(top, (49, 50), (26, 10), -15, 190, 350, (15, 15, 15), 5)
        # Region 2 (bottom-right): real text replaced (JP vertical bar -> CN cross)
        kl.cv2.rectangle(base, (120, 115), (128, 155), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (112, 130), (152, 138), (15, 15, 15), -1)

        prior = np.zeros((h, w), dtype=np.uint8)
        prior[36:66, 28:82] = 255   # false CTD on eyelash
        prior[110:160, 108:156] = 255  # true CTD on text
        raw = [[], [], [], []]
        translated = [[], [], [], []]

        mask, _text = kl.compose(base, top, raw, translated, prior)
        # Shifted eyelash must be rejected (0 covered), while real text is preserved
        self.assertEqual(int(np.count_nonzero(mask[36:66, 28:82] >= 128)), 0)
        self.assertTrue((mask[115:155, 120:128] == 255).all())

    def test_apply_roma_warp_fixes_global_scale_and_validates_homography(self):
        h, w = 240, 200
        base = np.full((h, w, 3), 240, dtype=np.uint8)
        # Draw structured manga-like grid & shapes so MAE reflects geometric alignment clearly
        for y in range(20, h - 20, 32):
            kl.cv2.line(base, (16, y), (w - 16, y), (25, 25, 25), 3)
        for x in range(20, w - 20, 32):
            kl.cv2.line(base, (x, 16), (x, h - 16), (25, 25, 25), 3)
        # Create `top` by scaling base by 1.02x around center and shifting by (+2, -2)
        cx, cy = w * 0.5, h * 0.5
        M_true = np.float32([
            [1.02, 0.0, cx * (1.0 - 1.02) + 2.0],
            [0.0, 1.02, cy * (1.0 - 1.02) - 2.0],
        ])
        top = kl.cv2.warpAffine(base, M_true, (w, h), flags=kl.cv2.INTER_CUBIC, borderMode=kl.cv2.BORDER_REPLICATE)

        # Build exact RoMa warp_AB grid mapping base coords -> top coords in [-1, 1]
        ph, pw = 60, 50
        yy, xx = np.mgrid[:ph, :pw]
        bx = (xx + 0.5) / pw * w
        by = (yy + 0.5) / ph * h
        tx = M_true[0, 0] * bx + M_true[0, 1] * by + M_true[0, 2]
        ty = M_true[1, 0] * bx + M_true[1, 1] * by + M_true[1, 2]
        warp = np.stack([tx / w * 2.0 - 1.0, ty / h * 2.0 - 1.0], axis=-1).astype(np.float32)
        conf = np.full((ph, pw), 0.95, dtype=np.float32)

        raw = [[], [], [], []]
        aligned = kl._apply_roma_warp(base, top, raw, warp, conf)
        mae_before = float(np.mean(np.abs(base.astype(np.int16) - top.astype(np.int16))))
        mae_after = float(np.mean(np.abs(base.astype(np.int16) - aligned.astype(np.int16))))
        self.assertLess(mae_after, mae_before * 0.35)

        # Extreme homography must be rejected by guard
        bad_H = np.float32([[1.4, 0.0, 0.0], [0.0, 1.4, 0.0], [0.0, 0.0, 1.0]])
        self.assertFalse(kl._is_valid_homography(bad_H, w, h))

    def test_oob_white_warp_border_blocks_cut_strip_without_touching_shared_margin(self):
        h, w = 240, 220
        # Case 1: full-bleed artwork in base; top is cut off on the right 40px (pure white OOB fill).
        base = np.full((h, w, 3), 245, dtype=np.uint8)
        for y in range(10, h - 10, 16):
            kl.cv2.line(base, (0, y), (w - 1, y + 6), (30, 30, 30), 3)
        top = base.copy()
        top[:, w - 40:] = 255  # OOB warp fill
        # Real translated text change inside valid canvas
        kl.cv2.rectangle(base, (40, 80), (75, 115), (255, 255, 255), -1)
        kl.cv2.rectangle(top, (40, 80), (75, 115), (255, 255, 255), -1)
        kl.cv2.rectangle(base, (52, 85), (60, 110), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (46, 94), (68, 102), (15, 15, 15), -1)

        eff_oob = np.zeros((h, w), dtype=bool)
        eff_oob[60:140, w - 55:w - 10] = True  # crosses OOB cut line
        eff_bleed = np.zeros((h, w), dtype=bool)
        eff_bleed[160:200, w - 65:w - 41] = True  # inside valid canvas, unchanged, only dilation touches OOB
        text_real = np.zeros((h, w), dtype=bool)
        text_real[80:115, 40:75] = True

        raw = [[text_real], [eff_oob, eff_bleed], [], []]
        translated = [[], [], [], []]
        prior = np.zeros((h, w), dtype=np.uint8)
        prior[60:140, w - 45:w - 5] = 255
        mask, rev = kl.compose(base, top, raw, translated, prior)
        # OOB strip must have zero mask and zero review_text (so anomaly_fill cannot paint it white)
        self.assertEqual(int(np.count_nonzero(mask[:, w - 40:] >= 128)), 0)
        self.assertEqual(int(np.count_nonzero(rev[:, w - 40:] >= 128)), 0)
        # Dilation-bleed false EFFECT must be rejected
        self.assertEqual(int(np.count_nonzero(mask[160:200, w - 65:w - 41] >= 128)), 0)
        # Real in-canvas text change must remain covered
        self.assertTrue((mask[85:110, 52:60] == 255).all())

        # Case 2: shared white margin on both base & top with an erased margin note in base must NOT be blocked
        base2 = np.full((h, w, 3), 255, dtype=np.uint8)
        for y in range(15, h - 15, 20):
            kl.cv2.line(base2, (0, y), (w - 50, y), (40, 40, 40), 2)
        top2 = base2.copy()
        kl.cv2.rectangle(base2, (w - 30, 90), (w - 16, 135), (15, 15, 15), -1)  # margin JP note erased in top2
        note_m = np.zeros((h, w), dtype=bool)
        note_m[85:140, w - 34:w - 12] = True
        mask2, _ = kl.compose(base2, top2, [[note_m], [], [], []], [[], [], [], []], np.zeros((h, w), np.uint8))
        self.assertTrue((mask2[90:135, w - 30:w - 16] == 255).all())

    def test_zero_strong_orphan_fragments_pruned_while_plain_bubbles_preserved(self):
        h, w = 200, 200
        base, top, bmask = self._make_bordered_bubble_pair(h, w)
        # Real change inside plain white bubble
        kl.cv2.rectangle(base, (92, 78), (104, 122), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (84, 94), (116, 106), (15, 15, 15), -1)
        # Outside bubble: shared thick black line with an unrelated zero-strong fragment next to it
        kl.cv2.line(base, (10, 20), (45, 20), (15, 15, 15), 5)
        kl.cv2.line(top, (10, 20), (45, 20), (15, 15, 15), 5)

        plain_cover = bmask.copy()
        active = plain_cover.copy()
        active[12:17, 15:40] = True  # zero-strong fragment stranded above shared line
        _, strong = kl._strong_ink_mask(
            kl.cv2.cvtColor(base, kl.cv2.COLOR_RGB2GRAY),
            kl.cv2.cvtColor(top, kl.cv2.COLOR_RGB2GRAY),
        )
        pruned = kl._prune_zero_strong_fragments(active, plain_cover, strong)
        # Zero-strong outside fragment removed
        self.assertFalse(pruned[12:17, 15:40].any())
        # Plain bubble interior (including white margins where strong==0) stays 100% intact
        self.assertTrue((pruned[plain_cover]).all())

    def test_retypeset_identical_symbol_on_stationary_bg_not_filtered_as_shifted_art(self):
        h, w = 220, 220
        base = np.full((h, w, 3), 250, dtype=np.uint8)
        # Draw stationary speed-lines background shared identically between base and top
        for y in range(12, h - 12, 14):
            kl.cv2.line(base, (0, y), (w - 1, y + 8), (60, 60, 60), 2)
        top = base.copy()
        # Clear a clean local lane and draw an identical ellipsis dot shifted by (+8, +6) in top
        kl.cv2.rectangle(base, (82, 82), (132, 128), (255, 255, 255), -1)
        kl.cv2.rectangle(top, (82, 82), (132, 128), (255, 255, 255), -1)
        kl.cv2.circle(base, (98, 98), 5, (15, 15, 15), -1)
        kl.cv2.circle(top, (106, 104), 5, (15, 15, 15), -1)
        # Real changed text elsewhere so compose() does not fall back to raw prior when dot is filtered
        kl.cv2.rectangle(base, (160, 155), (168, 195), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (150, 170), (190, 178), (15, 15, 15), -1)

        prior = np.zeros((h, w), dtype=np.uint8)
        prior[90:114, 90:116] = 255
        prior[150:200, 145:195] = 255
        mask, _text = kl.compose(base, top, [[], [], [], []], [[], [], [], []], prior)
        # Both the original dot and the re-typeset dot must be covered (not rejected as shifted art)
        self.assertTrue((mask[95:102, 95:102] == 255).all())
        self.assertTrue((mask[101:108, 103:110] == 255).all())

        # By contrast, if the ENTIRE textured panel truly shifted by (+8, +6), reject the dot patch
        M = np.float32([[1.0, 0.0, 8.0], [0.0, 1.0, 6.0]])
        top_shifted = kl.cv2.warpAffine(base, M, (w, h), borderMode=kl.cv2.BORDER_REPLICATE)
        # Clear shifted copy of the bottom-right text and replace with distinct CN horizontal bar
        kl.cv2.rectangle(top_shifted, (148, 150), (195, 205), (255, 255, 255), -1)
        kl.cv2.rectangle(top_shifted, (150, 170), (190, 178), (15, 15, 15), -1)
        mask_shifted, _ = kl.compose(base, top_shifted, [[], [], [], []], [[], [], [], []], prior)
        self.assertEqual(int(np.count_nonzero(mask_shifted[90:114, 90:116] >= 128)), 0)

    def test_border_crossing_prior_bridges_strong_slit_without_eating_clean_border(self):
        base, top, bmask = self._make_bordered_bubble_pair(200, 200)
        # Active text inside bubble so plain_cover activates
        kl.cv2.rectangle(base, (90, 90), (105, 120), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (85, 98), (112, 112), (15, 15, 15), -1)
        # Simulate border-crossing text where JP & CN overlap on the inner wall (blocking cn_only from inside)
        # while JP extends past the left border and top erases the border-rim slice inside bmask.
        kl.cv2.rectangle(base, (36, 92), (66, 110), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (36, 92), (55, 110), (255, 255, 255), -1)
        kl.cv2.rectangle(top, (56, 92), (66, 110), (15, 15, 15), -1)

        glyph_in = np.zeros((200, 200), dtype=bool)
        glyph_in[90:120, 90:105] = True
        prior = np.zeros((200, 200), dtype=np.uint8)
        prior[90:112, 34:68] = 255

        mask, _ = kl.compose(base, top, [[], [glyph_in], [bmask], []], [[], [], [bmask], []], prior)
        # Border-rim slice inside bmask (x=50..53, where base had dark JP stroke and top is white) must be bridged
        self.assertTrue((mask[96:106, 50:53] == 255).all())
        # Clean right border untouched
        self.assertEqual(int(mask[100, 150]), 0)

    def test_non_plain_room_does_not_suppress_prior_in_eroded_rim(self):
        # Screentone background where RF-DETR falsely tags white-outlined text as a narrow non-plain bubble.
        h, w = 220, 220
        base = np.full((h, w, 3), 150, dtype=np.uint8)
        base[::2, ::2] = 195
        top = base.copy()
        # Original JP text with white halo sits slightly left of CN text inside narrow non-plain bubble waist
        kl.cv2.rectangle(base, (72, 60), (96, 150), (255, 255, 255), -1)
        kl.cv2.rectangle(base, (75, 102), (82, 118), (15, 15, 15), -1)  # JP leftover in parent\core rim
        # CN text slightly to the right
        kl.cv2.rectangle(top, (82, 60), (104, 150), (255, 255, 255), -1)
        kl.cv2.rectangle(top, (86, 70), (98, 140), (15, 15, 15), -1)

        # Narrow non-plain bubble mask covering the text region (pinches thin at y=98..122 so core shrinks away)
        bmask = np.zeros((h, w), dtype=bool)
        bmask[60:150, 74:102] = True
        bmask[98:122, 83:102] = False  # narrow 9px waist (x=74..83) -> eroded away in core!
        cn_glyph = np.zeros((h, w), dtype=bool)
        cn_glyph[68:142, 84:100] = True
        prior = np.zeros((h, w), dtype=np.uint8)
        prior[60:150, 72:102] = 255  # CTD catches both JP leftover and CN text

        mask, _ = kl.compose(base, top, [[], [], [bmask], []], [[cn_glyph], [], [bmask], []], prior)
        # JP leftover ink & white halo in parent\core waist (y=102..118, x=75..82) must NOT be suppressed
        self.assertTrue((mask[102:118, 75:82] == 255).all())
        # Unchanged screentone inside a large non-plain room must NOT be blindly filled by CTD prior
        b_big = np.zeros((h, w), dtype=bool)
        b_big[30:190, 120:200] = True
        kl.cv2.rectangle(base, (150, 50), (170, 70), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (150, 50), (170, 70), (255, 255, 255), -1)
        prior2 = np.zeros((h, w), dtype=np.uint8)
        prior2[35:185, 125:195] = 255
        mask2, _ = kl.compose(base, top, [[], [], [b_big], []], [[], [], [b_big], []], prior2)
        self.assertTrue((mask2[52:68, 152:168] == 255).all())
        self.assertEqual(int(np.count_nonzero(mask2[120:175, 130:190] >= 128)), 0)

    def test_white_halo_rim_absorbs_outer_outline_without_leaking_on_screentone(self):
        h, w = 160, 160
        base = np.full((h, w, 3), 155, dtype=np.uint8)
        base[::2, ::2] = 190
        top = base.copy()
        # Original JP stroke with wide white outer halo (extending 6px past black stroke) on screentone
        kl.cv2.rectangle(base, (56, 56), (92, 92), (252, 252, 252), -1)
        kl.cv2.rectangle(base, (64, 64), (84, 84), (15, 15, 15), -1)
        # Detection mask covers only the inner black stroke so r+1 dilation leaves 2px white halo rim outside
        glyph = np.zeros((h, w), dtype=bool)
        glyph[64:84, 64:84] = True
        mask, _ = kl.compose(base, top, [[glyph], [], [], []], [[], [], [], []], np.zeros((h, w), np.uint8))
        # Outer white halo edge at x=58..61 (3px outside r+1 glyph mask at x=61) must be absorbed
        self.assertTrue((mask[66:82, 58:61] == 255).all())
        # Surrounding unchanged screentone remains completely untouched
        self.assertEqual(int(np.count_nonzero(mask[20:45, 20:140] >= 128)), 0)

    def test_apply_roma_warp_preserves_1px_glyph_exclusion_with_inter_area(self):
        h, w = 240, 200
        ph, pw = 20, 16  # 12x downsampling where naive uint8 resize drops 1px lines
        base = np.full((h, w, 3), 240, dtype=np.uint8)
        top = base.copy()
        glyph = np.zeros((h, w), dtype=bool)
        glyph[120, :] = True  # single 1px horizontal stroke at py == 10

        yy, xx = np.mgrid[:ph, :pw]
        nx = (xx + 0.5) / pw * 2.0 - 1.0
        ny = (yy + 0.5) / ph * 2.0 - 1.0
        warp = np.stack([nx, ny], axis=-1).astype(np.float32)
        conf = np.full((ph, pw), 0.95, dtype=np.float32)

        captured_pts = []
        orig_find_homography = kl.cv2.findHomography

        def _spy_find_homography(src, dst, *args, **kwargs):
            captured_pts.append(dst.copy())
            return orig_find_homography(src, dst, *args, **kwargs)

        with mock.patch.object(kl.cv2, 'findHomography', side_effect=_spy_find_homography):
            kl._apply_roma_warp(base, top, [[glyph], [], [], []], warp, conf)

        self.assertEqual(len(captured_pts), 1)
        pts_y = captured_pts[0][:, 1]
        # Row py=10 spans y in [120, 132); its center is 126.0 and must be fully excluded.
        self.assertFalse(np.any((pts_y >= 120.0) & (pts_y < 132.0)))

    def test_apply_roma_warp_narrow_image_returns_without_empty_mean_warning(self):
        h, w = 240, 2
        ph, pw = 160, 4
        base = np.full((h, w, 3), 240, dtype=np.uint8)
        top = np.full((h, w, 3), 235, dtype=np.uint8)
        yy, xx = np.mgrid[:ph, :pw]
        nx = (xx + 0.5) / pw * 2.0 - 1.0
        ny = (yy + 0.5) / ph * 2.0 - 1.0
        warp = np.stack([nx, ny], axis=-1).astype(np.float32)
        conf = np.zeros((ph, pw), dtype=np.float32)
        # 160 valid matches (>= 128) in sub-column 1 that drop out when resized to width=2.
        conf[:, 1] = 0.95

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', RuntimeWarning)
            out = kl._apply_roma_warp(base, top, [[], [], [], []], warp, conf)

        self.assertTrue(np.array_equal(out, top))
        self.assertFalse(any(issubclass(w_item.category, RuntimeWarning) for w_item in caught))


if __name__ == '__main__':
    unittest.main()
