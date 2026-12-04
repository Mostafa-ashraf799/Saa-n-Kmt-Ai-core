# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
"""اختبارات موجّه sakmt. الهاردوير والموديلات وهمية وبتتولد في مجلد مؤقت وبتتمسح."""
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_loader = importlib.machinery.SourceFileLoader("sakmt_cli", os.path.join(ROOT, "tools", "sakmt"))
_spec = importlib.util.spec_from_loader("sakmt_cli", _loader)
sk = importlib.util.module_from_spec(_spec)
_loader.exec_module(sk)

CPU_X86 = {"avx2": True, "avx512": False, "fma": True, "neon": False, "i8mm": False, "sve": False}
CPU_ARM = {"avx2": False, "avx512": False, "fma": False, "neon": True, "i8mm": True, "sve": False}


def hw(arch="x86_64", ram=16.0, gpus=None, npus=None, cpu=None):
    return {"arch": arch, "os": "linux", "cores": 8, "ram_total_gb": ram, "ram_avail_gb": ram,
            "cpu": cpu or (CPU_ARM if arch == "aarch64" else CPU_X86),
            "gpus": gpus or [], "npus": npus or []}


NV24 = {"vendor": "nvidia", "name": "RTX", "vram_gb": 24.0, "unified": False}
IGPU = {"vendor": "intel", "name": "intel igpu", "vram_gb": 0.0, "unified": True}


class Run:
    """تشغيل main() مع هاردوير مفترض، وإرجاع (exit, stdout, stderr)."""

    def __init__(self, test, hw_desc):
        self.test = test
        self.hwfile = os.path.join(test.tmp, "hw.json")
        with open(self.hwfile, "w") as f:
            json.dump(hw_desc, f)

    def __call__(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            # --hw-json لازم ييجي قبل أي `--` (اللي بعده بيتمرر للمحرك)
            code = sk.main([argv[0], "--hw-json", self.hwfile] + list(argv[1:]))
        return code, out.getvalue(), err.getvalue()


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="sakmt_launcher_")
        self.tmp = self._td.name

    def tearDown(self):
        self._td.cleanup()

    def model(self, model_type):
        d = os.path.join(self.tmp, "model_" + str(model_type))
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"model_type": model_type}, f)
        return d

    def plan(self, hw_desc, *args):
        code, out, err = Run(self, hw_desc)("plan", "--json", *args)
        self.assertEqual(code, 0, err)
        return json.loads(out)

    # --- اختيار النسخة ---
    def test_cpu_edition_x86_k3_uses_k3_engine(self):
        p = self.plan(hw(ram=16), self.model("kimi_k3"), "--trunk", "/t")
        self.assertEqual((p["edition"], p["engine"]), ("cpu", "k3"))
        a = p["argv"]
        trunk, cache = float(a[a.index("--trunk-gb") + 1]), float(a[a.index("--cache-gb") + 1])
        self.assertLessEqual(trunk + cache, p["ram_gb"])
        self.assertEqual(p["vram_gb"], 0.0)

    def test_arm_edition(self):
        p = self.plan(hw(arch="aarch64", ram=8), self.model("kimi_k3"), "--trunk", "/t", "--threads", "4")
        self.assertEqual((p["edition"], p["engine"]), ("arm", "k3"))
        self.assertIn("--threads", p["argv"])

    def test_gpu_edition_routes_k3_to_colibri_with_vram(self):
        p = self.plan(hw(ram=64, gpus=[NV24]), self.model("kimi_k3"))
        self.assertEqual((p["edition"], p["engine"]), ("gpu", "colibri"))
        self.assertAlmostEqual(p["vram_gb"], 24 * 0.9, places=2)
        a = p["argv"]
        self.assertEqual(a[a.index("--gpu") + 1], "auto")
        self.assertEqual(float(a[a.index("--vram") + 1]), p["vram_gb"])

    def test_explicit_vram_budget_honored(self):
        p = self.plan(hw(ram=64, gpus=[NV24]), self.model("qwen3"), "--vram-gb", "10")
        self.assertEqual(p["vram_gb"], 10.0)

    # --- ميزانية الرامات يحددها المطور (مش 8 GB بس) ---
    def test_any_ram_budget_is_honored(self):
        for gb in (1, 3, 12.5, 200):
            p = self.plan(hw(ram=16), self.model("qwen3"), "--ram-gb", str(gb))
            a = p["argv"]
            self.assertEqual(int(a[a.index("--ram") + 1]), max(1, round(gb)))
        self.assertTrue(any("أكبر من الرامات" in n for n in p["notes"]))  # 200 > 16: تحذير بس

    def test_k3_budgets_never_exceed_ram(self):
        for gb in (3, 8, 16, 64, 512):
            trunk, cache = sk.k3_budgets(gb)
            self.assertLessEqual(trunk + cache, gb, gb)

    # --- موديلات dense وغير معروفة تتسلّم لـ colibri ---
    def test_dense_model_goes_to_colibri_cpu(self):
        p = self.plan(hw(), self.model("qwen3"))
        self.assertEqual((p["engine"], p["edition"]), ("colibri", "cpu"))
        self.assertEqual(p["argv"][p["argv"].index("--gpu") + 1], "none")

    def test_igpu_enables_gpu_auto_on_cpu_edition(self):
        p = self.plan(hw(gpus=[IGPU]), self.model("qwen3"))
        self.assertEqual(p["edition"], "cpu")
        self.assertEqual(p["argv"][p["argv"].index("--gpu") + 1], "auto")
        self.assertEqual(p["vram_gb"], 0.0)

    def test_unknown_model_type_is_delegated(self):
        p = self.plan(hw(), self.model("totally_new_arch"))
        self.assertEqual(p["engine"], "colibri")

    def test_missing_config_is_noted_not_fatal(self):
        d = os.path.join(self.tmp, "empty")
        os.makedirs(d)
        p = self.plan(hw(), d)
        self.assertIsNone(p["model_type"])
        self.assertTrue(p["notes"])

    # --- أخطاء لازم تتمنع ---
    def test_gpu_edition_without_gpu_fails(self):
        code, _, err = Run(self, hw())("plan", self.model("qwen3"), "--edition", "gpu")
        self.assertEqual(code, 2)
        self.assertIn("كرت شاشة", err)

    def test_arm_edition_on_x86_fails(self):
        code, _, _ = Run(self, hw())("plan", self.model("qwen3"), "--edition", "arm")
        self.assertEqual(code, 2)

    def test_k3_engine_rejects_other_families_and_gpu(self):
        r = Run(self, hw(gpus=[NV24]))
        self.assertEqual(r("plan", self.model("qwen3"), "--engine", "k3")[0], 2)
        self.assertEqual(r("plan", self.model("kimi_k3"), "--engine", "k3", "--edition", "gpu")[0], 2)

    def test_nonpositive_ram_rejected(self):
        self.assertEqual(Run(self, hw())("plan", self.model("qwen3"), "--ram-gb", "0")[0], 2)

    def test_npu_is_reported_not_silently_used(self):
        p = self.plan(hw(npus=["/dev/accel/accel0"]), self.model("qwen3"))
        self.assertTrue(any("NPU" in n for n in p["notes"]))

    def test_extra_args_passed_through(self):
        p = self.plan(hw(), self.model("qwen3"), "--", "--topk", "4")
        self.assertEqual(p["argv"][-2:], ["--topk", "4"])

    # --- doctor على الجهاز الفعلي ---
    def test_doctor_real_machine(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = sk.main(["doctor", "--json"])
        self.assertEqual(code, 0)
        d = json.loads(out.getvalue())
        self.assertEqual(d["hw"]["arch"], os.uname().machine)
        self.assertGreater(d["hw"]["ram_total_gb"], 0)
        for k in ("avx2", "avx512", "neon"):
            self.assertIn(d["hw"]["cpu"][k], (True, False))
        self.assertIn(d["suggested_edition"], ("cpu", "gpu", "arm"))

    def test_run_refuses_when_engine_not_built(self):
        code, _, err = Run(self, hw())("run", self.model("qwen3"), "--engine", "k3")
        self.assertEqual(code, 2)  # k3 مرفوض لأن العائلة مش K3
        code, _, err = Run(self, hw())("run", self.model("kimi_k3"), "--engine", "k3")
        if not os.path.exists(os.path.join(sk.K3_DIR, "bin", "k3")):
            self.assertEqual(code, 2)
            self.assertIn("مش مبني", err)


if __name__ == "__main__":
    unittest.main(verbosity=2)
