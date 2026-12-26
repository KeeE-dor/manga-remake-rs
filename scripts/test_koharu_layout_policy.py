import contextlib
import importlib.util
import io
import os
import struct
import sys
import types
import unittest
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
        cv2_mod.INTER_CUBIC = 2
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


if __name__ == '__main__':
    unittest.main()
