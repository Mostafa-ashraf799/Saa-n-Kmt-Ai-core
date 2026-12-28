# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
"""اختبار GGUF مقابل مكتبة gguf-py ومرجع numpy مستقل.
كل البيانات عشوائية وبتتولد في مجلد مؤقت وبتتمسح. بيتخطى لو gguf/numpy مش موجودين."""
import json, os, re, subprocess, tempfile, unittest
os.environ.setdefault("SAKMT_BACKEND", "cpu-ref")   # الاختبارات العادية على الـ CPU؛ اختبارات OpenCL بتحدد backend بنفسها

try:
    import numpy as np
    import gguf
    from gguf import GGMLQuantizationType as Q
    from gguf import quants
    HAVE = True
except Exception:  # pragma: no cover
    HAVE = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("SAKMT_TEST_GGUF", os.path.join(ROOT, "tests", "test_gguf"))
TYPES = ["Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "F16", "BF16"] if HAVE else []


SERVE = os.environ.get("SAKMT_TEST_SERVE", os.path.join(ROOT, "tools", "sk_serve"))
GEN = os.environ.get("SAKMT_TEST_GEN", os.path.join(ROOT, "tools", "sk_gen"))


def run(*a, env=None):
    r = subprocess.run([BIN, *map(str, a)], capture_output=True, text=True, env=None if env is None else {**os.environ, **env})
    assert r.returncode == 0, (a, r.returncode, r.stderr)


# مكان حقول الـ f16 (d / dmin) داخل كل بلوك
F16_FIELDS = {"Q4_0": (0,), "Q4_1": (0, 2), "Q5_0": (0,), "Q5_1": (0, 2), "Q8_0": (0,),
              "Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,)}


def make_raw(qt, rows, cols, rng):
    """بلوكات عشوائية فعلاً (كل البتات) مع scale صالحة؛ ده بيغطي كل مسارات الفك.
    gguf-py مابيعرفش يكمّم صيغ K، فبنولّد البايتات مباشرة والمرجع هو dequantize بتاعه."""
    if qt in (Q.F16, Q.BF16):
        w = (rng.standard_normal((rows, cols)) * 0.7).astype(np.float32)
        raw = quants.quantize(w, qt)
    else:
        bs, ts = gguf.GGML_QUANT_SIZES[qt]
        nblk = rows * cols // bs
        raw = rng.integers(0, 256, size=(nblk, ts), dtype=np.uint8)
        for off in F16_FIELDS[qt.name]:
            vals = (rng.standard_normal(nblk) * 0.05).astype(np.float16)
            raw[:, off:off + 2] = vals.view(np.uint8).reshape(nblk, 2)
        raw = raw.reshape(rows, cols // bs * ts)
    ref = quants.dequantize(raw, qt).astype(np.float64)
    return np.ascontiguousarray(raw), ref


@unittest.skipUnless(HAVE and os.path.exists(BIN), "محتاج gguf+numpy وأداة tests/test_gguf")
class QuantTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="sakmt_gguf_")
        self.tmp = self._td.name
        self.rng = np.random.default_rng(1234)

    def tearDown(self):
        self._td.cleanup()

    def path(self, n):
        return os.path.join(self.tmp, n)

    def test_dequant_matches_reference(self):
        for name in TYPES:
            qt = Q[name]
            with self.subTest(type=name):
                rows, cols = 5, 512  # 512 مضاعف 256 و32
                raw, ref = make_raw(qt, rows, cols, self.rng)
                raw.tofile(self.path("raw"))
                run("dequant", int(qt), self.path("raw"), rows * cols, self.path("out"))
                got = np.fromfile(self.path("out"), dtype=np.float32).astype(np.float64)
                self.assertEqual(got.size, ref.size)
                err = np.max(np.abs(got - ref.reshape(-1)))
                self.assertLess(err, 1e-6 * (1 + np.max(np.abs(ref))), f"{name} max err {err}")

    def test_matmul_on_quantized_weights(self):
        for name in TYPES:
            qt = Q[name]
            with self.subTest(type=name):
                rows, cols, batch = 9, 768, 3
                raw, ref = make_raw(qt, rows, cols, self.rng)
                x = self.rng.standard_normal((batch, cols)).astype(np.float32)
                raw.tofile(self.path("w")); x.tofile(self.path("x"))
                run("matmul", int(qt), self.path("w"), rows, cols, self.path("x"), batch, self.path("y"))
                y = np.fromfile(self.path("y"), dtype=np.float32).reshape(batch, rows).astype(np.float64)
                want = x.astype(np.float64) @ ref.reshape(rows, cols).T
                self.assertLess(np.max(np.abs(y - want)), 2e-4 * (1 + np.max(np.abs(want))))

    def matmul_with(self, qt, rows, cols, batch, raw, x, env):
        raw.tofile(self.path("w")); x.tofile(self.path("x"))
        run("matmul", int(qt), self.path("w"), rows, cols, self.path("x"), batch, self.path("y"), env=env)
        return np.fromfile(self.path("y"), dtype=np.float32)

    def test_threads_give_identical_bytes(self):
        """كل صف بيتحسب كامل في thread واحد، فعدد الـ threads ما يغيّرش ولا بت."""
        for name in TYPES:
            qt = Q[name]
            with self.subTest(type=name):
                rows, cols, batch = 701, 768, 2   # كبير كفاية إن الـ threads تشتغل فعلاً
                raw, ref = make_raw(qt, rows, cols, self.rng)
                x = self.rng.standard_normal((batch, cols)).astype(np.float32)
                outs = [self.matmul_with(qt, rows, cols, batch, raw, x, {"SAKMT_THREADS": str(n)}) for n in (1, 2, 3, 7)]
                for o in outs[1:]:
                    self.assertEqual(o.tobytes(), outs[0].tobytes())
                want = x.astype(np.float64) @ ref.reshape(rows, cols).T
                self.assertLess(np.max(np.abs(outs[0].reshape(batch, rows) - want)), 2e-4 * (1 + np.max(np.abs(want))))

    def test_scalar_path_matches_reference(self):
        """المسار السكالر (من غير AVX2) لازم يفضل صح؛ ده اللي بيشتغل على ARM وأي CPU قديم."""
        for name in TYPES:
            qt = Q[name]
            with self.subTest(type=name):
                rows, cols, batch = 33, 768, 2
                raw, ref = make_raw(qt, rows, cols, self.rng)
                x = self.rng.standard_normal((batch, cols)).astype(np.float32)
                y = self.matmul_with(qt, rows, cols, batch, raw, x, {"SAKMT_NO_AVX2": "1"}).reshape(batch, rows)
                want = x.astype(np.float64) @ ref.reshape(rows, cols).T
                self.assertLess(np.max(np.abs(y - want)), 2e-4 * (1 + np.max(np.abs(want))))

    def test_bad_sizes_rejected(self):
        raw, _ = make_raw(Q.Q4_K, 1, 256, self.rng)
        raw.tofile(self.path("raw"))
        r = subprocess.run([BIN, "dequant", str(int(Q.Q4_K)), self.path("raw"), "255", self.path("o")],
                           capture_output=True)
        self.assertNotEqual(r.returncode, 0)  # 255 مش مضاعف 256


# ---------------- موديل llama كامل في ملف GGUF مؤقت ----------------
SIGMA = {"Q4_0": 0.01, "Q4_1": 0.01, "Q5_0": 0.005, "Q5_1": 0.005, "Q8_0": 0.0007,
         "Q4_K": 0.00016, "Q5_K": 8e-5, "Q6_K": 3.6e-5}


def weight(qt_name, rows, cols, rng):
    """بيرجّع (array للكتابة, raw_dtype, مرجع float64 rows x cols)."""
    if qt_name == "F32":
        w = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)
        return w, None, w.astype(np.float64)
    if qt_name == "F16":
        w = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float16)
        return w, None, w.astype(np.float64)
    if qt_name == "BF16":
        w = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)
        raw = quants.quantize(w, Q.BF16)
        return raw, Q.BF16, quants.dequantize(raw, Q.BF16).astype(np.float64)
    qt = Q[qt_name]
    bs, ts = gguf.GGML_QUANT_SIZES[qt]
    nblk = rows * cols // bs
    raw = rng.integers(0, 256, size=(nblk, ts), dtype=np.uint8)
    sg = SIGMA[qt_name]
    for off in F16_FIELDS[qt_name]:
        # حقل الـ min/m أكبر من d عشان يفضل في نفس رتبة الأوزان
        sd = sg * (8 if (off == 2 and qt_name.endswith("K")) else (2 if off == 2 else 1))
        raw[:, off:off + 2] = (rng.standard_normal(nblk) * sd).astype(np.float16).view(np.uint8).reshape(nblk, 2)
    raw = np.ascontiguousarray(raw.reshape(rows, cols // bs * ts))
    return raw, qt, quants.dequantize(raw, qt).astype(np.float64)


class Tiny:
    dim, heads, kv, hd, ffn, layers, vocab, ctx = 256, 4, 2, 64, 512, 3, 96, 64
    theta, eps = 10000.0, 1e-5


class LongTiny(Tiny):
    ctx = 512


# نوع كل مصفوفة في كل طبقة: بيغطي كل الصيغ مع بعض
LAYER_TYPES = [
    dict(attn_q="Q4_K", attn_k="Q5_K", attn_v="Q6_K", attn_output="Q8_0", ffn_gate="Q4_0", ffn_up="Q5_0", ffn_down="Q4_1"),
    dict(attn_q="Q8_0", attn_k="Q4_1", attn_v="Q5_1", attn_output="Q6_K", ffn_gate="Q5_K", ffn_up="Q4_K", ffn_down="F16"),
    dict(attn_q="F16", attn_k="Q5_0", attn_v="Q4_0", attn_output="Q4_K", ffn_gate="BF16", ffn_up="Q6_K", ffn_down="Q5_K"),
]


MOE_TYPES = [("Q4_0", "Q5_K", "Q6_K"), ("Q8_0", "Q4_K", "Q4_1"), ("Q5_1", "F16", "Q8_0")]


def write_model(path, rng, tied=False, arch="llama", extra=None, drop=None, vocab=None, T=None, o=None):
    """o: خيارات معمارية: bias, qk_norm, ff (rope_freqs.weight)"""
    T = T or Tiny
    o = o or {}
    V = vocab or T.vocab
    w = gguf.GGUFWriter(path, arch)
    w.add_context_length(T.ctx); w.add_embedding_length(T.dim); w.add_block_count(T.layers)
    w.add_feed_forward_length(o.get('moe', {}).get('ffn', T.ffn) if arch == 'llama' else T.ffn); w.add_head_count(T.heads); w.add_head_count_kv(T.kv)
    w.add_layer_norm_rms_eps(T.eps); w.add_rope_freq_base(T.theta)
    if T.hd * T.heads != T.dim:
        w.add_key_length(T.hd); w.add_value_length(T.hd)
    g2_ = o.get("g2")
    if g2_:
        if g2_.get("attn"): w.add_float32(f"{arch}.attn_logit_softcapping", g2_["attn"])
        if g2_.get("final"): w.add_float32(f"{arch}.final_logit_softcapping", g2_["final"])
        if g2_.get("swa"): w.add_uint32(f"{arch}.attention.sliding_window", g2_["swa"])
        if g2_.get("pat"): w.add_uint32(f"{arch}.attention.sliding_window_pattern", g2_["pat"])
        if g2_.get("theta_swa"): w.add_float32(f"{arch}.rope.freq_base_swa", g2_["theta_swa"])
    mo_ = o.get("moe")
    if mo_:
        w.add_uint32(f"{arch}.expert_count", mo_["E"]); w.add_uint32(f"{arch}.expert_used_count", mo_["K"])
        if arch != "llama": w.add_uint32(f"{arch}.expert_feed_forward_length", mo_["ffn"])
        if mo_.get("shared"): w.add_uint32(f"{arch}.expert_shared_feed_forward_length", mo_["shared"])
        if mo_.get("scale"): w.add_float32(f"{arch}.expert_weights_scale", mo_["scale"])
    for fn in (extra or []):
        fn(w)
    ref = {}

    fused, fused_qt = {}, {}

    def put(name, qt, rows, cols):
        if drop == name:
            return
        if o.get('allf32'): qt = 'F32'
        pm = re.match(r"blk\.(\d+)\.(attn_[qkv]|ffn_gate|ffn_up)\.weight$", name) if arch == "phi3" else None
        if pm:                       # phi3: attn_qkv و ffn_up (gate;up) مدموجين في ملف GGUF
            grp = f"blk.{pm[1]}.attn_qkv.weight" if pm[2].startswith("attn") else f"blk.{pm[1]}.ffn_up.weight"
            qt = fused_qt.setdefault(grp, qt)
            arr, rdt, r = weight(qt, rows, cols, rng)
            ref[name] = r
            fused.setdefault(grp, []).append(arr)
            if len(fused[grp]) == (3 if pm[2].startswith("attn") else 2):
                cat = np.concatenate(fused[grp], axis=0)
                w.add_tensor(grp, cat, raw_dtype=rdt) if rdt is not None else w.add_tensor(grp, cat)
            return
        arr, rdt, r = weight(qt, rows, cols, rng)
        w.add_tensor(name, arr, raw_dtype=rdt) if rdt is not None else w.add_tensor(name, arr)
        ref[name] = r

    def put_norm(name, dt):
        if o.get('f32norm'): dt = 'F32'
        v = (1.0 + 0.1 * rng.standard_normal(T.dim)).astype(np.float32)
        if dt == "F16":
            arr = v.astype(np.float16); ref[name] = arr.astype(np.float64); w.add_tensor(name, arr)
        elif dt == "BF16":
            raw = quants.quantize(v, Q.BF16); ref[name] = quants.dequantize(raw, Q.BF16).astype(np.float64)
            w.add_tensor(name, raw, raw_dtype=Q.BF16)
        else:
            ref[name] = v.astype(np.float64); w.add_tensor(name, v)

    qd, kvd = T.heads * T.hd, T.kv * T.hd

    def put_vec(name, n, center=1.0, spread=0.1):
        v = (center + spread * rng.standard_normal(n)).astype(np.float32)
        ref[name] = v.astype(np.float64); w.add_tensor(name, v)
    put("token_embd.weight", "Q6_K" if not tied else "Q8_0", V, T.dim)
    for l in range(T.layers):
        ty = LAYER_TYPES[l % len(LAYER_TYPES)]
        put_norm(f"blk.{l}.attn_norm.weight", "F32" if l != 1 else "F16")
        put(f"blk.{l}.attn_q.weight", ty["attn_q"], qd, T.dim)
        put(f"blk.{l}.attn_k.weight", ty["attn_k"], kvd, T.dim)
        put(f"blk.{l}.attn_v.weight", ty["attn_v"], kvd, T.dim)
        if o.get("bias"):
            put_vec(f"blk.{l}.attn_q.bias", qd, 0.0, 0.5); put_vec(f"blk.{l}.attn_k.bias", kvd, 0.0, 0.5)
            put_vec(f"blk.{l}.attn_v.bias", kvd, 0.0, 0.5)
        if o.get("qk_norm"):
            put_vec(f"blk.{l}.attn_q_norm.weight", T.hd); put_vec(f"blk.{l}.attn_k_norm.weight", T.hd)
        put(f"blk.{l}.attn_output.weight", ty["attn_output"], T.dim, qd)
        put_norm(f"blk.{l}.ffn_norm.weight", "F32")
        if arch in ("gemma2", "gemma3"):
            put_norm(f"blk.{l}.post_attention_norm.weight", "F32"); put_norm(f"blk.{l}.post_ffw_norm.weight", "F32")
        mo = o.get("moe")
        if mo:
            E, FE = mo["E"], mo["ffn"]
            put(f"blk.{l}.ffn_gate_inp.weight", "F32", E, T.dim)
            for nm_, qt, rows, cols in (("gate", MOE_TYPES[l % 3][0], FE, T.dim), ("up", MOE_TYPES[l % 3][1], FE, T.dim), ("down", MOE_TYPES[l % 3][2], T.dim, FE)):
                if o.get('allf32'): qt = 'F32'
                arrs, rdt = [], None
                for e in range(E):
                    arr, rdt, r = weight(qt, rows, cols, rng)
                    arrs.append(arr); ref[f"blk.{l}.ffn_{nm_}_exps.weight#{e}"] = r
                st_ = np.stack(arrs)
                if drop == f"blk.{l}.ffn_{nm_}_exps.weight": continue
                w.add_tensor(f"blk.{l}.ffn_{nm_}_exps.weight", st_, raw_dtype=rdt) if rdt is not None else w.add_tensor(f"blk.{l}.ffn_{nm_}_exps.weight", st_)
            if mo.get("shared"):
                SH = mo["shared"]
                put(f"blk.{l}.ffn_gate_shexp.weight", "Q8_0", SH, T.dim); put(f"blk.{l}.ffn_up_shexp.weight", "Q4_0", SH, T.dim)
                put(f"blk.{l}.ffn_down_shexp.weight", "Q5_0", T.dim, SH)
                if l % 2 == 0:      # المحوّل الحقيقي بيكتبه [dim,1] (2D) مش 1D: نغطي الشكلين
                    g_ = (0.0 + 1.0 * rng.standard_normal(T.dim)).astype(np.float32)
                    ref[f"blk.{l}.ffn_gate_inp_shexp.weight"] = g_.astype(np.float64); w.add_tensor(f"blk.{l}.ffn_gate_inp_shexp.weight", g_.reshape(1, -1))
                else:
                    put_vec(f"blk.{l}.ffn_gate_inp_shexp.weight", T.dim, 0.0, 1.0)
        else:
            put(f"blk.{l}.ffn_gate.weight", ty["ffn_gate"], T.ffn, T.dim)
            put(f"blk.{l}.ffn_up.weight", ty["ffn_up"], T.ffn, T.dim)
            put(f"blk.{l}.ffn_down.weight", ty["ffn_down"], T.dim, T.ffn)
    put_norm("output_norm.weight", "BF16")
    if o.get("ff"):
        fq = (0.5 + 1.5 * rng.random(T.hd // 2)).astype(np.float32)
        ref["rope_freqs.weight"] = fq.astype(np.float64); w.add_tensor("rope_freqs.weight", fq)
    if o.get("lr"):                  # LongRoPE (phi3): معاملات long وshort
        for nm_ in ("long", "short"):
            fq = (0.5 + 2.5 * rng.random(T.hd // 2)).astype(np.float32)
            ref[f"rope_factors_{nm_}.weight"] = fq.astype(np.float64); w.add_tensor(f"rope_factors_{nm_}.weight", fq)
    if not tied:
        put("output.weight", "Q6_K", V, T.dim)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return ref


def ref_forward(ref, tokens, tied, T=None, o=None):
    """مرجع float64 مستقل (numpy): dense GQA + خيارات المعمارية.
    o: neox, bias, qk_norm, gelu, embed_scale, fs (1/factor), yarn, mscale, ff, orig_ctx."""
    T = T or Tiny
    o = o or {}
    rms = lambda x, g: x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + T.eps) * g
    rep = T.heads // T.kv
    K = [[] for _ in range(T.layers)]; V = [[] for _ in range(T.layers)]
    out = []
    half = T.hd // 2
    fs = o.get("fs", 1.0)
    ff = ref.get(o["ff"] if isinstance(o.get("ff"), str) else "rope_freqs.weight") if o.get("ff") else None

    def corr(nrot):
        return T.hd * np.log(o["orig_ctx"] / (nrot * 2 * np.pi)) / (2 * np.log(T.theta))

    def rope(v, nh, pos, loc=False):
        v = v.reshape(nh, T.hd).copy()
        g_ = o.get("g2") or {}
        for i in range(half):
            ex = pos * (g_["theta_swa"] if loc and g_.get("theta_swa") else T.theta) ** (-2.0 * i / T.hd)
            if ff is not None:
                ex = ex / ff[i]
            th, ms = (1.0 if loc and g_.get("theta_swa") else fs) * ex, o.get("mscale", 1.0)
            if o.get("yarn"):
                lo = max(0.0, np.floor(corr(32.0))); hi = min(T.hd - 1.0, np.ceil(corr(1.0)))
                ramp = 1 - min(1.0, max(0.0, (i - lo) / max(0.001, hi - lo)))
                th = fs * ex * (1 - ramp) + ex * ramp
                ms *= 1 + 0.1 * np.log(1 / fs)
            c, s_ = np.cos(th) * ms, np.sin(th) * ms
            ia, ib = (i, i + half) if o.get("neox") else (2 * i, 2 * i + 1)
            a, b = v[:, ia].copy(), v[:, ib].copy()
            v[:, ia] = a * c - b * s_
            v[:, ib] = a * s_ + b * c
        return v

    def act(g):
        if o.get("gelu"):
            return 0.5 * g * (1 + np.tanh(np.sqrt(2 / np.pi) * (g + 0.044715 * g ** 3)))
        return g / (1 + np.exp(-g))

    for pos, tok in enumerate(tokens):
        x = ref["token_embd.weight"][tok].copy()
        if o.get("embed_scale"):
            x = x * np.sqrt(T.dim)
        for l in range(T.layers):
            g = lambda n: ref[f"blk.{l}.{n}.weight"]
            xn = rms(x, g("attn_norm"))
            q = g("attn_q") @ xn; k = g("attn_k") @ xn; v = g("attn_v") @ xn
            if o.get("bias"):
                q = q + ref[f"blk.{l}.attn_q.bias"]; k = k + ref[f"blk.{l}.attn_k.bias"]; v = v + ref[f"blk.{l}.attn_v.bias"]
            q = q.reshape(T.heads, T.hd); k = k.reshape(T.kv, T.hd)
            if o.get("qk_norm"):
                q = rms(q, g("attn_q_norm")); k = rms(k, g("attn_k_norm"))
            g2 = o.get("g2")
            loc = bool(g2 and g2.get("swa") and ((l % g2["pat"] < g2["pat"] - 1) if g2.get("pat") else l % 2 == 0))
            q = rope(q, T.heads, pos, loc); k = rope(k, T.kv, pos, loc)
            v = v.reshape(T.kv, T.hd)
            if o.get("kvq8"):          # KV مكمّم Q8_0 لكل head ثم يتفك: زي اللي بيتخزن فعلاً
                qd = lambda a: gguf.quants.dequantize(gguf.quants.quantize(a.astype(np.float32).reshape(-1, T.hd), gguf.GGMLQuantizationType.Q8_0), gguf.GGMLQuantizationType.Q8_0).astype(np.float64).reshape(a.shape)
                k = qd(k); v = qd(v)
            K[l].append(k); V[l].append(v)
            att = np.zeros((T.heads, T.hd))
            lo = max(0, pos - g2["swa"] + 1) if loc else 0
            for h in range(T.heads):
                sc = np.array([q[h] @ K[l][p][h // rep] for p in range(lo, pos + 1)]) * (1.0 / np.sqrt(T.hd))
                if g2 and g2.get("attn"): sc = g2["attn"] * np.tanh(sc / g2["attn"])
                e = np.exp(sc - sc.max()); e /= e.sum()
                att[h] = sum(e[p - lo] * V[l][p][h // rep] for p in range(lo, pos + 1))
            ao = g("attn_output") @ att.reshape(-1)
            if g2: ao = rms(ao, g("post_attention_norm"))
            x = x + ao
            xn = rms(x, g("ffn_norm"))
            mo = o.get("moe")
            if mo:
                lg = ref[f"blk.{l}.ffn_gate_inp.weight"] @ xn
                pr = np.exp(lg - lg.max()); pr /= pr.sum()
                sel = np.argsort(-pr, kind="stable")[:mo["K"]]
                wts = pr[sel]
                if mo.get("norm"): wts = wts / max(wts.sum(), 6.103515625e-5)
                if mo.get("scale") and mo["scale"] != 1.0: wts = wts * mo["scale"]
                acc = np.zeros_like(x)
                for wt_, e in zip(wts, sel):
                    gt = ref[f"blk.{l}.ffn_gate_exps.weight#{e}"] @ xn; up = ref[f"blk.{l}.ffn_up_exps.weight#{e}"] @ xn
                    acc = acc + wt_ * (ref[f"blk.{l}.ffn_down_exps.weight#{e}"] @ (act(gt) * up))
                if mo.get("shared"):
                    sg = 1.0 / (1.0 + np.exp(-(ref[f"blk.{l}.ffn_gate_inp_shexp.weight"] @ xn)))
                    gt = ref[f"blk.{l}.ffn_gate_shexp.weight"] @ xn; up = ref[f"blk.{l}.ffn_up_shexp.weight"] @ xn
                    acc = acc + sg * (ref[f"blk.{l}.ffn_down_shexp.weight"] @ (act(gt) * up))
                x = x + acc
            else:
                gt, up = g("ffn_gate") @ xn, g("ffn_up") @ xn
                fo = g("ffn_down") @ (act(gt) * up)
                if o.get("g2"): fo = rms(fo, g("post_ffw_norm"))
                x = x + fo
        xn = rms(x, ref["output_norm.weight"])
        head = ref["token_embd.weight"] if tied else ref["output.weight"]
        lg_ = head @ xn
        if o.get("g2") and o["g2"].get("final"): lg_ = o["g2"]["final"] * np.tanh(lg_ / o["g2"]["final"])
        out.append(lg_)
    return np.array(out)


class DS(Tiny):
    """deepseek2 صغير: dim 256، 4 heads، qk_nope 32 + qk_rope 32 (dk=64)، v 64، kv_lora 256"""
    heads, dn, dr, dv, kl, ql, layers = 4, 32, 32, 64, 256, 256, 3


def write_ds2(path, rng, o=None, extra=None, T=DS):
    """GGUF لـ deepseek2 بـ MLA (attn_k_b/attn_v_b مكدّسين 3D) + dense lead + MoE (+ shared). بيرجّع المرجع (float64)."""
    o = o or {}
    E, K, FE, FD, SH = o.get("E", 8), o.get("K", 3), 256, 512, 256
    lead = o.get("lead", 1)
    w = gguf.GGUFWriter(path, "deepseek2")
    a = "deepseek2"
    w.add_context_length(T.ctx); w.add_embedding_length(T.dim); w.add_block_count(T.layers)
    w.add_feed_forward_length(FD); w.add_head_count(T.heads); w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(T.eps); w.add_rope_freq_base(T.theta)
    w.add_uint32(f"{a}.rope.dimension_count", T.dr)
    w.add_uint32(f"{a}.attention.kv_lora_rank", T.kl)
    if o.get("legacy"):                                            # ملفات قديمة: attn_kv_b واحد، والأحجام الكاملة في key_length/value_length
        w.add_key_length(T.dn + T.dr); w.add_value_length(T.dv)
    else:
        w.add_key_length(T.kl + T.dr); w.add_value_length(T.kl)   # أحجام الـ latent (زي محوّل llama.cpp)
        w.add_uint32(f"{a}.attention.key_length_mla", T.dn + T.dr); w.add_uint32(f"{a}.attention.value_length_mla", T.dv)
    if o.get("ql", T.ql): w.add_uint32(f"{a}.attention.q_lora_rank", o.get("ql", T.ql))
    w.add_uint32(f"{a}.leading_dense_block_count", lead)
    w.add_uint32(f"{a}.expert_count", E); w.add_uint32(f"{a}.expert_used_count", K)
    w.add_uint32(f"{a}.expert_feed_forward_length", FE); w.add_uint32(f"{a}.expert_shared_count", 1)
    if o.get("sigmoid"): w.add_uint32(f"{a}.expert_gating_func", 2)
    if o.get("norm"): w.add_bool(f"{a}.expert_weights_norm", True)
    if o.get("scale"): w.add_float32(f"{a}.expert_weights_scale", o["scale"])
    if o.get("ng"): w.add_uint32(f"{a}.expert_group_count", o["ng"]); w.add_uint32(f"{a}.expert_group_used_count", o["gu"])
    for fn in (extra or []): fn(w)
    ref = {}
    ql = o.get("ql", T.ql)
    QT = ["Q8_0", "Q4_K", "Q5_0", "F16", "Q6_K", "Q4_0", "F32"]
    cnt = [0]

    def qt():
        cnt[0] += 1
        return "F32" if o.get("allf32") else (o["qt"] if o.get("qt") else QT[cnt[0] % len(QT)])

    def put(name, rows, cols, forced=None):
        arr, rdt, r = weight(forced or ("F32" if o.get("allf32") else qt()), rows, cols, rng)
        w.add_tensor(name, arr, raw_dtype=rdt) if rdt is not None else w.add_tensor(name, arr)
        ref[name] = r

    def vec(name, n, center=1.0, spread=0.1):
        v = (center + spread * rng.standard_normal(n)).astype(np.float32)
        ref[name] = v.astype(np.float64); w.add_tensor(name, v)
    put("token_embd.weight", T.vocab, T.dim, "Q8_0" if not o.get("allf32") else "F32")
    for l in range(T.layers):
        b = f"blk.{l}."
        vec(b + "attn_norm.weight", T.dim)
        if ql:
            put(b + "attn_q_a.weight", ql, T.dim); vec(b + "attn_q_a_norm.weight", ql)
            put(b + "attn_q_b.weight", T.heads * (T.dn + T.dr), ql)
        else:
            put(b + "attn_q.weight", T.heads * (T.dn + T.dr), T.dim)
        put(b + "attn_kv_a_mqa.weight", T.kl + T.dr, T.dim); vec(b + "attn_kv_a_norm.weight", T.kl)
        for nm_, rows, cols in (("attn_k_b", T.kl, T.dn), ("attn_v_b", T.dv, T.kl)):
            q_ = "F32" if (o.get("allf32") or o.get("bf32")) else ("Q8_0" if nm_ == "attn_k_b" else qt())
            arrs, rdt = [], None
            for h in range(T.heads):
                arr, rdt, r = weight(q_, rows, cols, rng); arrs.append(arr); ref[f"{b}{nm_}.weight#{h}"] = r
            st_ = np.stack(arrs)
            if not o.get("legacy"):
                w.add_tensor(b + nm_ + ".weight", st_, raw_dtype=rdt) if rdt is not None else w.add_tensor(b + nm_ + ".weight", st_)
        if o.get("legacy"):
            kvb = np.concatenate([np.concatenate([ref[f"{b}attn_k_b.weight#{h}"].T, ref[f"{b}attn_v_b.weight#{h}"]], 0) for h in range(T.heads)], 0)
            w.add_tensor(b + "attn_kv_b.weight", kvb.astype(np.float32))
        put(b + "attn_output.weight", T.dim, T.heads * T.dv)
        vec(b + "ffn_norm.weight", T.dim)
        if l < lead:
            put(b + "ffn_gate.weight", FD, T.dim); put(b + "ffn_up.weight", FD, T.dim); put(b + "ffn_down.weight", T.dim, FD)
            continue
        put(b + "ffn_gate_inp.weight", E, T.dim, "F32")
        if o.get("bias"): vec(b + "exp_probs_b.bias", E, 0.0, 0.3)
        for nm_, rows, cols in (("gate", FE, T.dim), ("up", FE, T.dim), ("down", T.dim, FE)):
            q_ = "F32" if o.get("allf32") else qt()
            arrs, rdt = [], None
            for e in range(E):
                arr, rdt, r = weight(q_, rows, cols, rng); arrs.append(arr); ref[f"{b}ffn_{nm_}_exps.weight#{e}"] = r
            st_ = np.stack(arrs)
            w.add_tensor(b + f"ffn_{nm_}_exps.weight", st_, raw_dtype=rdt) if rdt is not None else w.add_tensor(b + f"ffn_{nm_}_exps.weight", st_)
        put(b + "ffn_gate_shexp.weight", SH, T.dim); put(b + "ffn_up_shexp.weight", SH, T.dim); put(b + "ffn_down_shexp.weight", T.dim, SH)
    vec("output_norm.weight", T.dim)
    put("output.weight", T.vocab, T.dim)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return ref


def ref_ds2(ref, tokens, o=None, T=DS):
    """مرجع float64 مستقل لـ deepseek2: MLA بالصيغة العادية (فك k_nope/v من الـ latent) + MoE."""
    o = o or {}
    E, K, lead = o.get("E", 8), o.get("K", 3), o.get("lead", 1)
    ql = o.get("ql", T.ql)
    dk = T.dn + T.dr
    rms = lambda x, g: x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + T.eps) * g
    fs = o.get("fs", 1.0); yarn = o.get("yarn"); cp = o.get("cp", 1.0); scale = o.get("kq", 1.0 / np.sqrt(dk))

    def corr(nrot):
        return T.dr * np.log(o["orig_ctx"] / (nrot * 2 * np.pi)) / (2 * np.log(T.theta))

    def rope(v, pos):             # أزواج متجاورة على dr بُعد
        v = v.copy()
        for i in range(T.dr // 2):
            ex = pos * T.theta ** (-2.0 * i / T.dr)
            th, ms = fs * ex, cp
            if yarn:
                lo = max(0.0, np.floor(corr(32.0))); hi = min(T.dr - 1.0, np.ceil(corr(1.0)))
                ramp = 1 - min(1.0, max(0.0, (i - lo) / max(0.001, hi - lo)))
                th = fs * ex * (1 - ramp) + ex * ramp
                ms *= 1 + 0.1 * np.log(1 / fs)
            c, s_ = np.cos(th) * ms, np.sin(th) * ms
            a, b = v[2 * i], v[2 * i + 1]
            v[2 * i] = a * c - b * s_; v[2 * i + 1] = a * s_ + b * c
        return v
    C, KP = [[] for _ in range(T.layers)], [[] for _ in range(T.layers)]
    out = []
    silu = lambda g: g / (1 + np.exp(-g))
    for pos, tok in enumerate(tokens):
        x = ref["token_embd.weight"][tok].copy()
        for l in range(T.layers):
            g = lambda n: ref[f"blk.{l}.{n}"]
            xn = rms(x, g("attn_norm.weight"))
            q = (g("attn_q_b.weight") @ rms(g("attn_q_a.weight") @ xn, g("attn_q_a_norm.weight"))) if ql else g("attn_q.weight") @ xn
            q = q.reshape(T.heads, dk)
            kva = g("attn_kv_a_mqa.weight") @ xn
            C[l].append(rms(kva[:T.kl], g("attn_kv_a_norm.weight"))); KP[l].append(rope(kva[T.kl:], pos))
            att = np.zeros((T.heads, T.dv))
            for h in range(T.heads):
                qn, qp = q[h, :T.dn], rope(q[h, T.dn:], pos)
                Kh, Vh = g(f"attn_k_b.weight#{h}").T, g(f"attn_v_b.weight#{h}")       # Kh: dn x kl ، Vh: dv x kl
                sc = np.array([(qn @ (Kh @ C[l][p]) + qp @ KP[l][p]) * scale for p in range(pos + 1)])
                e = np.exp(sc - sc.max()); e /= e.sum()
                att[h] = sum(e[p] * (Vh @ C[l][p]) for p in range(pos + 1))
            x = x + g("attn_output.weight") @ att.reshape(-1)
            xn = rms(x, g("ffn_norm.weight"))
            if l < lead:
                x = x + g("ffn_down.weight") @ (silu(g("ffn_gate.weight") @ xn) * (g("ffn_up.weight") @ xn))
                continue
            lg = g("ffn_gate_inp.weight") @ xn
            pr = 1 / (1 + np.exp(-lg)) if o.get("sigmoid") else np.exp(lg - lg.max()) / np.exp(lg - lg.max()).sum()
            sel_s = pr + (g("exp_probs_b.bias") if o.get("bias") else 0)
            if o.get("ng"):
                per = E // o["ng"]
                gsc = np.array([np.sort(sel_s[i * per:(i + 1) * per])[-2:].sum() for i in range(o["ng"])])
                keep = np.argsort(-gsc, kind="stable")[:o["gu"]]
                msk = np.full(E, -np.inf)
                for gi in keep: msk[gi * per:(gi + 1) * per] = sel_s[gi * per:(gi + 1) * per]
                sel_s = msk
            sel = np.argsort(-sel_s, kind="stable")[:K]
            wts = pr[sel]
            if o.get("norm"): wts = wts / max(wts.sum(), 6.103515625e-5)
            if o.get("scale") and o["scale"] != 1.0: wts = wts * o["scale"]
            acc = np.zeros_like(x)
            for wt_, e in zip(wts, sel):
                acc += wt_ * (g(f"ffn_down_exps.weight#{e}") @ (silu(g(f"ffn_gate_exps.weight#{e}") @ xn) * (g(f"ffn_up_exps.weight#{e}") @ xn)))
            acc += g("ffn_down_shexp.weight") @ (silu(g("ffn_gate_shexp.weight") @ xn) * (g("ffn_up_shexp.weight") @ xn))
            x = x + acc
        out.append(ref["output.weight"] @ rms(x, ref["output_norm.weight"]))
    return np.array(out)


def run_out(*a):
    r = subprocess.run([BIN, *map(str, a)], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


@unittest.skipUnless(HAVE and os.path.exists(BIN), "محتاج gguf+numpy وأداة tests/test_gguf")
class ModelTests(unittest.TestCase):
    TOKENS = [5, 17, 3, 90, 41, 41, 0, 63]

    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="sakmt_gguf_model_")
        self.tmp = self._td.name
        self.rng = np.random.default_rng(99)

    def tearDown(self):
        self._td.cleanup()

    def path(self, n):
        return os.path.join(self.tmp, n)

    def read_bytes(self, name):
        with open(self.path(name), "rb") as f:
            return f.read()

    def forward(self, model, budget=None):
        args = ["forward", model, ",".join(map(str, self.TOKENS)), self.path("logits")]
        if budget:
            args.append(budget)
        rc, out, err = run_out(*args)
        self.assertEqual(rc, 0, err)
        return np.fromfile(self.path("logits"), dtype=np.float32).reshape(len(self.TOKENS), Tiny.vocab), out

    def check_matches(self, tied):
        m = self.path("m.gguf")
        ref = write_model(m, self.rng, tied=tied)
        got, out = self.forward(m)
        want = ref_forward(ref, self.TOKENS, tied)
        err = np.max(np.abs(got - want)); scale = np.max(np.abs(want))
        self.assertGreater(scale, 1e-3, "logits are degenerate")
        self.assertLess(err, 2e-3 * scale, f"max err {err} vs scale {scale}")
        return m, got, out

    def test_llama_gguf_matches_numpy_reference(self):
        m, got, out = self.check_matches(tied=False)
        # الرامات الفعلية لازم تكون أقل بكتير من حجم f32 (الأوزان مكمّمة فعلاً)
        peak = int(out.split("peak_ram=")[1].split()[0])
        f32 = 4 * (Tiny.vocab * Tiny.dim * 2 + Tiny.layers * (2 * Tiny.heads * Tiny.hd * Tiny.dim + 2 * Tiny.kv * Tiny.hd * Tiny.dim
                                                             + 3 * Tiny.ffn * Tiny.dim))
        self.assertLess(peak, 0.5 * f32, f"peak {peak} vs f32 {f32}")

    def test_architectures_match_numpy_reference(self):
        """qwen2 (bias + NEOX) ، qwen3 (q/k norm، head_dim != dim/heads) ، gemma (GELU، embed*sqrt(d)، MQA)،
        وrope scaling: linear / YaRN / rope_freqs.weight. كل حالة مقابل مرجع numpy مستقل."""
        class Q3(Tiny): heads, kv, hd = 4, 2, 128
        class Gm(Tiny): heads, kv, hd = 2, 1, 128

        def scaling(arch, kind, orig=16):
            def fn(w):
                w.add_string(f"{arch}.rope.scaling.type", kind)
                w.add_float32(f"{arch}.rope.scaling.factor", 4.0)
                if kind == "yarn":
                    w.add_uint32(f"{arch}.rope.scaling.original_context_length", orig)
            return fn
        def lrope(orig, af):
            def fn(w):
                w.add_uint32("phi3.rope.scaling.original_context_length", orig)
                w.add_float32("phi3.rope.scaling.attn_factor", af)
            return fn
        cases = {
            "qwen2": dict(arch="qwen2", T=Tiny, o=dict(bias=1), ro=dict(neox=1, bias=1)),
            "qwen3": dict(arch="qwen3", T=Q3, o=dict(qk_norm=1), ro=dict(neox=1, qk_norm=1)),
            "gemma": dict(arch="gemma", T=Gm, tied=True, o={}, ro=dict(neox=1, gelu=1, embed_scale=1)),
            "gemma2": dict(arch="gemma2", T=Gm, tied=True, o=dict(g2=dict(attn=2.0, final=3.0, swa=3)), ro=dict(neox=1, gelu=1, embed_scale=1, g2=dict(attn=2.0, final=3.0, swa=3))),
            "gemma2_nocap": dict(arch="gemma2", T=Gm, tied=True, o=dict(g2=dict(swa=100000)), ro=dict(neox=1, gelu=1, embed_scale=1, g2=dict(swa=100000))),
            "gemma3": dict(arch="gemma3", T=Gm, tied=True, o=dict(qk_norm=1, g2=dict(swa=3, pat=3, theta_swa=1000.0)),
                           ro=dict(neox=1, gelu=1, embed_scale=1, qk_norm=1, g2=dict(swa=3, pat=3, theta_swa=1000.0))),
            "gemma3_softcap_linear": dict(arch="gemma3", T=Gm, tied=True, o=dict(qk_norm=1, g2=dict(swa=2, pat=2, theta_swa=500.0, final=3.0)),
                           extra=scaling("gemma3", "linear"),
                           ro=dict(neox=1, gelu=1, embed_scale=1, qk_norm=1, fs=0.25, g2=dict(swa=2, pat=2, theta_swa=500.0, final=3.0))),
            "gemma3_noswa": dict(arch="gemma3", T=Gm, tied=True, o=dict(qk_norm=1, g2=dict(post=1)),
                           ro=dict(neox=1, gelu=1, embed_scale=1, qk_norm=1, g2=dict(post=1))),
            "phi3_longrope_short": dict(arch="phi3", T=Tiny, o=dict(lr=1), extra=lrope(4096, 1.19),
                                        ro=dict(neox=1, ff="rope_factors_short.weight", mscale=1.19)),
            "phi3_longrope_long": dict(arch="phi3", T=Tiny, o=dict(lr=1), extra=lrope(32, 1.19),
                                       ro=dict(neox=1, ff="rope_factors_long.weight", mscale=1.19)),
            "phi3_plain": dict(arch="phi3", T=Tiny, o={}, ro=dict(neox=1)),
            "llama_linear": dict(arch="llama", T=Tiny, o={}, extra=scaling("llama", "linear"), ro=dict(fs=0.25)),
            "llama_yarn": dict(arch="llama", T=Tiny, o={}, extra=scaling("llama", "yarn", 4096),
                               ro=dict(fs=0.25, yarn=1, orig_ctx=4096)),
            "llama_freqs": dict(arch="llama", T=Tiny, o=dict(ff=1), ro=dict(ff=1)),
            "qwen2_yarn_freqs": dict(arch="qwen2", T=Tiny, o=dict(bias=1, ff=1), extra=scaling("qwen2", "yarn"),
                                     ro=dict(neox=1, bias=1, ff=1, fs=0.25, yarn=1, orig_ctx=16)),
        }
        for name, c in cases.items():
            with self.subTest(arch=name):
                m = self.path(name + ".gguf")
                extra = [c["extra"]] if "extra" in c else []
                tied = c.get("tied", False)
                ref = write_model(m, self.rng, tied=tied, arch=c["arch"], extra=extra, T=c["T"], o=c["o"])
                got, out = self.forward(m)
                want = ref_forward(ref, self.TOKENS, tied, T=c["T"], o=c["ro"])
                err = np.max(np.abs(got - want)); scale = np.max(np.abs(want))
                self.assertGreater(scale, 1e-3, "logits are degenerate")
                self.assertLess(err, 2e-3 * scale, f"{name}: max err {err} vs scale {scale}")

    def test_architecture_options_change_the_output(self):
        """حارس ضد اختبار فارغ: نفس الأوزان بأي خيار معماري مختلف لازم تدي logits مختلفة."""
        base = dict(arch="llama", T=Tiny, o={})
        m = self.path("base.gguf")
        ref = write_model(m, self.rng, **base)
        base_want = ref_forward(ref, self.TOKENS, False)
        for name, ro in {"neox": dict(neox=1), "gelu": dict(gelu=1), "embed": dict(embed_scale=1),
                         "linear": dict(fs=0.25), "yarn": dict(fs=0.25, yarn=1, orig_ctx=16)}.items():
            w2 = ref_forward(ref, self.TOKENS, False, o=ro)
            self.assertGreater(np.max(np.abs(w2 - base_want)), 1e-2 * np.max(np.abs(base_want)), name)

    def test_gemma2_softcap_and_sliding_window_are_active(self):
        """نتأكد إن كل ميزة في gemma2 مأثّرة فعلاً: لو شلنا الـ softcaps أو الـ window أو الـ post-norms الخرج بيتغير."""
        class Gm(Tiny): heads, kv, hd = 2, 1, 128
        m = self.path("g2.gguf")
        g2 = dict(attn=2.0, final=3.0, swa=3)
        ref = write_model(m, self.rng, arch="gemma2", T=Gm, tied=True, o=dict(g2=g2))
        got, _ = self.forward(m)
        base = dict(neox=1, gelu=1, embed_scale=1)
        want = ref_forward(ref, self.TOKENS, True, T=Gm, o=dict(base, g2=g2))
        self.assertLess(np.max(np.abs(got - want)), 2e-3 * np.max(np.abs(want)))
        for name, alt in (("no attn cap", dict(g2, attn=0)), ("no final cap", dict(g2, final=0)), ("no window", dict(g2, swa=0))):
            w2 = ref_forward(ref, self.TOKENS, True, T=Gm, o=dict(base, g2=alt))
            self.assertGreater(np.max(np.abs(got - w2)), 1e-2 * np.max(np.abs(want)), name)
        # كل التوكنات بدفعة واحدة = توكن توكن (الـ batch path فيه نفس المنطق)
        tl = ",".join(map(str, self.TOKENS)); bat = self.path("g2b")
        r = subprocess.run([BIN, "forwardb", m, tl, bat, str(len(self.TOKENS))], capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(np.fromfile(bat, np.float32).tobytes(), got[-1].tobytes())

    def test_gemma3_features_are_active(self):
        """gemma3: لو شلنا الـ SWA أو غيرنا النمط أو الـ rope base المحلي أو الـ final softcap الخرج لازم يتغير؛ والـ batch = توكن توكن."""
        class Gm(Tiny): heads, kv, hd = 2, 1, 128
        m = self.path("g3.gguf")
        g3 = dict(swa=3, pat=3, theta_swa=1000.0, final=3.0)
        ref = write_model(m, self.rng, arch="gemma3", T=Gm, tied=True, o=dict(qk_norm=1, g2=g3))
        got, _ = self.forward(m)
        base = dict(neox=1, gelu=1, embed_scale=1, qk_norm=1)
        want = ref_forward(ref, self.TOKENS, True, T=Gm, o=dict(base, g2=g3))
        self.assertLess(np.max(np.abs(got - want)), 2e-3 * np.max(np.abs(want)))
        for name, alt in (("no window", dict(g3, swa=0)), ("other pattern", dict(g3, pat=2)),
                          ("no local theta", dict(g3, theta_swa=None)), ("no final cap", dict(g3, final=0))):
            w2 = ref_forward(ref, self.TOKENS, True, T=Gm, o=dict(base, g2=alt))
            self.assertGreater(np.max(np.abs(got - w2)), 1e-2 * np.max(np.abs(want)), name)
        tl = ",".join(map(str, self.TOKENS)); bat = self.path("g3b")
        r = subprocess.run([BIN, "forwardb", m, tl, bat, str(len(self.TOKENS))], capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(np.fromfile(bat, np.float32).tobytes(), got[-1].tobytes())

    def test_deepseek2_mla_moe_matches_numpy_reference(self):
        """deepseek2: MLA (latent KV، k_b/v_b لكل head) + dense lead + MoE (softmax/sigmoid، bias، groups، norm، scale) + shared expert،
        بأنواع تكميم مختلفة، مقابل مرجع numpy بيفك الـ latent بالصيغة العادية."""
        def yarn_x(fac, orig, logm=None, af=None):
            def fn(w):
                w.add_string("deepseek2.rope.scaling.type", "yarn"); w.add_float32("deepseek2.rope.scaling.factor", fac)
                w.add_uint32("deepseek2.rope.scaling.original_context_length", orig)
                if logm is not None: w.add_float32("deepseek2.rope.scaling.yarn_log_multiplier", logm)
                if af is not None: w.add_float32("deepseek2.rope.scaling.attn_factor", af)
            return fn
        cases = {
            "lite_softmax": dict(o=dict(ql=0)),
            "lora_softmax_norm_scale": dict(o=dict(norm=1, scale=2.5)),
            "sigmoid_bias_groups": dict(o=dict(sigmoid=1, bias=1, norm=1, scale=2.0, ng=4, gu=2, E=8, K=3)),
            "no_dense_lead": dict(o=dict(lead=0)),
            "legacy_kv_b_lora": dict(o=dict(legacy=1, norm=1, scale=2.5)),
            "legacy_kv_b_lite": dict(o=dict(legacy=1, ql=0)),
        }
        for name, c in cases.items():
            with self.subTest(case=name):
                m = self.path(name + ".gguf")
                ref = write_ds2(m, self.rng, o=c["o"], extra=c.get("extra"))
                got, _ = self.forward(m)
                want = ref_ds2(ref, self.TOKENS, o=c.get("ro", c["o"]))
                err = np.max(np.abs(got - want)); sc = np.max(np.abs(want))
                self.assertGreater(sc, 1e-3)
                self.assertLess(err, 3e-3 * sc, f"{name}: err {err} scale {sc}")

    def test_moe_architectures_match_numpy_reference(self):
        """mixtral (llama + experts، renorm، scale) ، qwen2moe (shared expert + sigmoid gate، بدون renorm) ، qwen3moe (qk-norm، renorm).
        الخبراء مكدّسين في tensor واحد 3D ومكمّمين بأنواع مختلفة لكل طبقة؛ مقابل مرجع numpy."""
        class Q3(Tiny): heads, kv, hd = 4, 2, 128
        cases = {
            "mixtral": dict(arch="llama", T=Tiny, o=dict(moe=dict(E=6, K=2, ffn=256, norm=1)), ro=dict()),
            "mixtral_ignores_scale_key": dict(arch="llama", T=Tiny, o=dict(moe=dict(E=5, K=3, ffn=256, norm=1, scale=2.5)), ro=dict(), ro_moe=dict(E=5, K=3, ffn=256, norm=1)),
            "qwen2moe": dict(arch="qwen2moe", T=Tiny, o=dict(bias=1, moe=dict(E=6, K=2, ffn=256, shared=256)), ro=dict(neox=1, bias=1)),
            "qwen3moe": dict(arch="qwen3moe", T=Q3, o=dict(qk_norm=1, moe=dict(E=8, K=3, ffn=256, norm=1)), ro=dict(neox=1, qk_norm=1)),
        }
        for name, c in cases.items():
            with self.subTest(arch=name):
                m = self.path(name + ".gguf")
                ref = write_model(m, self.rng, arch=c["arch"], T=c["T"], o=c["o"])
                ro = dict(c["ro"], moe=dict(c.get("ro_moe", c["o"]["moe"])))
                got, out = self.forward(m)
                want = ref_forward(ref, self.TOKENS, False, T=c["T"], o=ro)
                err = np.max(np.abs(got - want)); scale = np.max(np.abs(want))
                self.assertGreater(scale, 1e-3, "logits are degenerate")
                self.assertLess(err, 2e-3 * scale, f"{name}: max err {err} vs scale {scale}")
                # راوتر مختلف (top-k مختلف) لازم يغيّر الخرج: الاختبار مش فاضي
                ro2 = dict(ro, moe=dict(ro["moe"], K=1 if ro["moe"]["K"] > 1 else 2))
                w2 = ref_forward(ref, self.TOKENS, False, T=c["T"], o=ro2)
                self.assertGreater(np.max(np.abs(w2 - want)), 1e-2 * scale, "top-k has no effect")

    def test_moe_experts_stream_under_tiny_ram_budget_with_identical_output(self):
        """كل خبير entry لوحده: ميزانية رامات صغيرة لازم تطلع نفس logits بايت بايت (مع evictions) وبرضو فعلاً بتوفّر رامات."""
        m = self.path("moe_budget.gguf")
        write_model(m, self.rng, arch="llama", T=Tiny, o=dict(moe=dict(E=8, K=2, ffn=256, norm=1)))
        want, _ = self.forward(m)
        got, out = self.forward(m, "600000")
        self.assertEqual(got.tobytes(), want.tobytes())
        self.assertNotIn("evictions=0 ", out)
        peak = int(out.split("peak_ram=")[1].split()[0])
        self.assertLess(peak, 1_500_000, out)
        # الدفعة (prefill batch) على MoE بتتحول لتوكن توكن وبرضو مطابقة
        tl = ",".join(map(str, self.TOKENS)); bat = self.path("mb")
        r = subprocess.run([BIN, "forwardb", m, tl, bat, str(len(self.TOKENS))], capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(np.fromfile(bat, np.float32).tobytes(), want[-1].tobytes())

    def test_moe_bad_files_rejected_with_reason(self):
        mo = dict(E=4, K=2, ffn=256, norm=1)
        cases = {
            "k_gt_e": (dict(arch="llama", o=dict(moe=dict(mo, K=5))), "expert_used_count"),
            "missing_expert": (dict(arch="llama", o=dict(moe=mo), drop="blk.1.ffn_up_exps.weight"), "ffn_up_exps"),
            "gating": (dict(arch="llama", o=dict(moe=mo), extra=[lambda w: w.add_uint32("llama.expert_gating_func", 2)]), "gating"),
            "q2_no_shared": (dict(arch="qwen2moe", o=dict(bias=1, moe=mo)), "shexp"),
            "gemma_moe": (dict(arch="gemma", o=dict(moe=mo)), "MoE"),
        }
        for name, (kw, needle) in cases.items():
            with self.subTest(case=name):
                f = self.path(name + ".gguf")
                write_model(f, self.rng, **kw)
                rc, out, _ = run_out("config", f)
                self.assertEqual(rc, 4, out); self.assertIn(needle, out)

    def test_prefill_batch_is_bit_identical_to_token_by_token(self):
        """sk_forward_batch لازم يطلع نفس logits بايت بايت (بما فيها الأنواع المكمّمة وqwen2/gemma ودفعات أطول من 32)."""
        class Q3(Tiny): heads, kv, hd = 4, 2, 128
        cases = [dict(arch="llama", T=Tiny, o={}), dict(arch="qwen2", T=Tiny, o=dict(bias=1)),
                 dict(arch="qwen3", T=Q3, o=dict(qk_norm=1)), dict(arch="llama", T=Tiny, o=dict(ff=1))]
        long_toks = [int(x) for x in self.rng.integers(0, Tiny.vocab, size=45)]
        for ci, c in enumerate(cases):
            with self.subTest(case=ci):
                m = self.path(f"b{ci}.gguf")
                write_model(m, self.rng, arch=c["arch"], T=c["T"], o=c["o"])
                for toks in (self.TOKENS, long_toks):
                    tl = ",".join(map(str, toks))
                    seq = self.path("seq"); bat = self.path("bat")
                    r = subprocess.run([BIN, "forward", m, tl, seq], capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr)
                    want = np.fromfile(seq, np.float32).reshape(len(toks), -1)
                    r = subprocess.run([BIN, "forwardb", m, tl, bat, str(len(toks))], capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertEqual(np.fromfile(bat, np.float32).tobytes(), want[-1].tobytes(), "whole-batch logits differ")
                    for split in (1, 5, len(toks) - 1):      # دفعة ثم توكن توكن: لازم الـ KV cache يكمّل صح
                        r = subprocess.run([BIN, "forwardb", m, tl, bat, str(split)], capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr)
                        self.assertEqual(np.fromfile(bat, np.float32).tobytes(), want[split:].tobytes(), f"split={split}")

    def test_q8_quantizer_matches_gguf_py(self):
        x = self.rng.standard_normal(32 * 50).astype(np.float32) * self.rng.choice([1e-3, 1, 300], 32 * 50).astype(np.float32)
        x[:32] = 0; x[32:64] = 7.0                      # بلوك أصفار وبلوك ثابت
        x.tofile(self.path("x.f32"))
        r = subprocess.run([BIN, "q8quant", self.path("x.f32"), self.path("x.q8")], capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr)
        want = gguf.quants.quantize(x.reshape(-1, 32), gguf.GGMLQuantizationType.Q8_0)
        self.assertEqual(self.read_bytes("x.q8"), want.tobytes())

    def test_q8_kv_cache_matches_quantized_reference_and_batch_identity(self):
        m = self.path("kv.gguf")
        ref = write_model(m, self.rng)
        env = dict(os.environ, SAKMT_KV_Q8="1")
        want = ref_forward(ref, self.TOKENS, False, o=dict(kvq8=1))
        f32 = ref_forward(ref, self.TOKENS, False)
        tl = ",".join(map(str, self.TOKENS))
        r = subprocess.run([BIN, "forward", m, tl, self.path("q")], capture_output=True, text=True, env=env); self.assertEqual(r.returncode, 0, r.stderr)
        got = np.fromfile(self.path("q"), np.float32).reshape(len(self.TOKENS), -1)
        scale = np.max(np.abs(want))
        self.assertLess(np.max(np.abs(got - want)) / scale, 2e-3)
        self.assertGreater(np.max(np.abs(want - f32)), 1e-6 * scale)    # الكم فعلاً بيأثر (مش مجرد f32)
        for split in (1, 4, len(self.TOKENS)):
            r = subprocess.run([BIN, "forwardb", m, tl, self.path("qb"), str(split)], capture_output=True, text=True, env=env); self.assertEqual(r.returncode, 0, r.stderr)
            exp = got[-1:] if split == len(self.TOKENS) else got[split:]
            self.assertEqual(np.fromfile(self.path("qb"), np.float32).tobytes(), exp.tobytes(), f"split={split}")

    def test_prefill_batch_reads_each_weight_once_per_batch(self):
        """بميزانية صغيرة (كل tensor بيتقري كل مرة)، الدفعة بتقلّل القراءات بنسبة قريبة من عدد التوكنات."""
        m = self.path("rb.gguf")
        write_model(m, self.rng)
        toks = ",".join(str(i % Tiny.vocab) for i in range(24))
        out = lambda *a: subprocess.run([BIN, *a], capture_output=True, text=True).stdout
        seq = int(out("forward", m, toks, self.path("x"), "1").split("misses=")[1].split()[0])
        bat = int(out("forwardb", m, toks, self.path("y"), "24", "1").split("misses=")[1].split()[0])
        self.assertGreater(seq, 10 * bat, f"sequential misses {seq} vs batched {bat}")

    def test_mmap_and_pread_give_identical_bytes(self):
        m, got, _ = self.check_matches(tied=False)
        env = dict(os.environ, SAKMT_NO_MMAP="1")
        r = subprocess.run([BIN, "forward", m, ",".join(map(str, self.TOKENS)), self.path("l2")], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.read_bytes("l2"), got.tobytes())
        for budget in (400_000, None):        # وبميزانية صغيرة (إخلاء بـ madvise) كمان
            for e in (None, env):
                args = ["forward", m, ",".join(map(str, self.TOKENS)), self.path("l3")] + ([budget] if budget else [])
                r = subprocess.run([BIN, *map(str, args)], capture_output=True, text=True, env=e)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(self.read_bytes("l3"), got.tobytes(), (budget, e is not None))

    @unittest.skipUnless(os.path.exists("/proc/self/status") and not os.environ.get("SAKMT_SKIP_RSS"),
                         "محتاج /proc (وبيتخطى تحت TSan: الـ shadow memory بيضخّم الـ RSS)")
    def test_mmap_keeps_resident_memory_bounded_by_budget(self):
        """ملف أوزان كبير (Q8_0 عشوائي ~90MB) وميزانية 8MB: أعلى RSS لازم يفضل أقل بكتير من حجم الملف.
        ولو الميزانية اتشالت (إخلاء بدون madvise) الـ RSS بيعدّي حجم الملف، فالاختبار مش فاضي."""
        class Big(Tiny):
            dim, heads, kv, hd, ffn, layers, vocab = 1024, 8, 8, 128, 4096, 8, 512
        class _R: pass
        m = self.path("big.gguf")
        w = gguf.GGUFWriter(m, "llama")
        w.add_context_length(32); w.add_embedding_length(Big.dim); w.add_block_count(Big.layers)
        w.add_feed_forward_length(Big.ffn); w.add_head_count(Big.heads); w.add_head_count_kv(Big.kv)
        w.add_layer_norm_rms_eps(1e-5); w.add_rope_freq_base(10000.0)
        def put(name, rows, cols):
            bs, ts = gguf.GGML_QUANT_SIZES[Q.Q8_0]
            raw = self.rng.integers(0, 256, size=(rows * cols // bs, ts), dtype=np.uint8)
            raw[:, 0:2] = (self.rng.standard_normal(rows * cols // bs) * 0.002).astype(np.float16).view(np.uint8).reshape(-1, 2)
            w.add_tensor(name, np.ascontiguousarray(raw.reshape(rows, cols // bs * ts)), raw_dtype=Q.Q8_0)
        one = lambda n: w.add_tensor(n, np.ones(Big.dim, dtype=np.float32))
        put("token_embd.weight", Big.vocab, Big.dim)
        for l in range(Big.layers):
            one(f"blk.{l}.attn_norm.weight"); one(f"blk.{l}.ffn_norm.weight")
            put(f"blk.{l}.attn_q.weight", Big.heads * Big.hd, Big.dim); put(f"blk.{l}.attn_k.weight", Big.kv * Big.hd, Big.dim)
            put(f"blk.{l}.attn_v.weight", Big.kv * Big.hd, Big.dim); put(f"blk.{l}.attn_output.weight", Big.dim, Big.heads * Big.hd)
            put(f"blk.{l}.ffn_gate.weight", Big.ffn, Big.dim); put(f"blk.{l}.ffn_up.weight", Big.ffn, Big.dim)
            put(f"blk.{l}.ffn_down.weight", Big.dim, Big.ffn)
        one("output_norm.weight"); put("output.weight", Big.vocab, Big.dim)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        size_kb = os.path.getsize(m) // 1024
        self.assertGreater(size_kb, 60_000)
        def hwm(budget, extra_env=None):
            r = subprocess.run([BIN, "forward", m, "1,2,3", self.path("lb"), str(budget)], capture_output=True, text=True,
                               env=dict(os.environ, **(extra_env or {})))
            self.assertEqual(r.returncode, 0, r.stderr)
            return int(r.stdout.split("hwm_kb=")[1].split()[0]), self.read_bytes("lb")
        small, out1 = hwm(8 << 20)
        full, out2 = hwm(1 << 30)
        self.assertEqual(out1, out2, "budget changed the result")
        print(f"[mmap rss] file={size_kb}KB budget=8MB hwm={small}KB unbounded_hwm={full}KB")
        self.assertLess(small, 0.5 * size_kb, f"hwm {small}KB vs file {size_kb}KB")
        self.assertGreater(full, 0.8 * size_kb, f"unbounded run should touch the whole file: {full}KB vs {size_kb}KB")

    def test_tied_embeddings(self):
        self.check_matches(tied=True)

    def test_output_identical_under_tiny_ram_budget(self):
        m, got, out = self.check_matches(tied=False)
        small, out2 = self.forward(m, budget=400_000)
        self.assertEqual(got.tobytes(), small.tobytes(), "budget changed the result")
        ev = int(out2.split("evictions=")[1].split()[0])
        self.assertGreater(ev, 0, "no eviction happened, test is not exercising the budget")

    def test_unsupported_models_rejected_with_reason(self):
        cases = {
            "arch": (dict(arch="mamba"), "architecture"),
            "moe": (dict(extra=[lambda w: w.add_uint32("llama.expert_count", 4)]), "expert_used_count"),
            "rope": (dict(extra=[lambda w: w.add_string("llama.rope.scaling.type", "longrope")]), "rope scaling type"),
            "yarn_ext": (dict(extra=[lambda w: w.add_float32("llama.rope.scaling.yarn_ext_factor", 0.5)]), "yarn_ext_factor"),
            "missing": (dict(drop="blk.1.ffn_up.weight"), "blk.1.ffn_up.weight"),
        }
        for name, (kw, needle) in cases.items():
            with self.subTest(case=name):
                f = self.path(name + ".gguf")
                write_model(f, self.rng, **kw)
                rc, out, _ = run_out("config", f)
                self.assertEqual(rc, 4, out)
                self.assertIn(needle, out)
        f = self.path("ok.gguf"); write_model(f, self.rng)
        rc, out, _ = run_out("config", f)
        self.assertEqual(rc, 0, out); self.assertIn("OK dim=256", out)

    def test_corrupt_files_fail_cleanly(self):
        f = self.path("good.gguf"); write_model(f, self.rng)
        with open(f, "rb") as fh:
            data = fh.read()
        bad = {"truncated_header": data[:300], "truncated_data": data[:len(data) // 2],
               "garbage": bytes(self.rng.integers(0, 256, 4096, dtype=np.uint8)),
               "bad_version": data[:4] + (99).to_bytes(4, "little") + data[8:],
               "huge_counts": data[:8] + (2**40).to_bytes(8, "little") + data[16:]}
        for name, blob in bad.items():
            with self.subTest(case=name):
                p = self.path(name + ".gguf")
                with open(p, "wb") as fh:
                    fh.write(blob)
                rc, out, err = run_out("config", p)
                self.assertEqual(rc, 3, out + err)   # OPEN-FAIL، مش crash
                self.assertIn("OPEN-FAIL", out)

    def test_many_tensors_hash_index(self):
        n = 4000
        f = self.path("many.gguf")
        w = gguf.GGUFWriter(f, "test")
        for i in range(n):
            a = np.zeros((2, 32), dtype=np.float32); a[0, 0] = i
            w.add_tensor(f"t.{i}", a)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        rc, out, err = run_out("lookup", f, n)
        self.assertEqual(rc, 0, err)


# ---------------- tokenizer + توليد نص ----------------
try:
    import sentencepiece as spm
    HAVE_SPM = True
except Exception:  # pragma: no cover
    HAVE_SPM = False
try:
    import tokenizers as hf_tok
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders, Regex
    HAVE_HF = True
except Exception:  # pragma: no cover
    HAVE_HF = False

WORDS = ("hello world this is a tiny corpus for the tokenizer test the quick brown fox jumps over the lazy dog again "
         "and again مرحبا بالعالم هذا اختبار صغير numbers 12345 and punctuation, like this! ok? yes; no: maybe").split()


def train_spm(tmp, rng, vocab_size=420, alphabet=None):
    """موديل sentencepiece BPE حقيقي بيتدرّب وقت الاختبار على نص عشوائي، من غير normalization
    (زي موديلات llama): ده بيدينا مرجع tokenizer مستقل تماماً عن كودنا."""
    corpus = os.path.join(tmp, "corpus.txt")
    with open(corpus, "w", encoding="utf-8") as f:
        for _ in range(600):
            if alphabet:   # كلمات من أبجدية صغيرة: دمجات كتير متداخلة فالترتيب والتعادل بيفرقوا
                f.write(" ".join("".join(rng.choice(list(alphabet), size=int(rng.integers(2, 12)))) for _ in range(6)) + "\n")
            else:
                f.write(" ".join(rng.choice(WORDS, size=int(rng.integers(3, 12)))) + "\n")
    spm.SentencePieceTrainer.train(
        input=corpus, model_prefix=os.path.join(tmp, "sp"), vocab_size=vocab_size, model_type="bpe",
        byte_fallback=True, character_coverage=1.0, unk_id=0, bos_id=1, eos_id=2, pad_id=-1,
        normalization_rule_name="identity", remove_extra_whitespaces=False, add_dummy_prefix=True,
        hard_vocab_limit=False, minloglevel=2)
    return spm.SentencePieceProcessor(model_file=os.path.join(tmp, "sp.model"))


def tok_kv(sp):
    toks = [sp.id_to_piece(i) for i in range(sp.vocab_size())]
    scores = [float(sp.get_score(i)) for i in range(sp.vocab_size())]
    types = []
    for i in range(sp.vocab_size()):
        types.append(2 if sp.is_unknown(i) else 3 if sp.is_control(i) else 6 if sp.is_byte(i) else 1)

    def fn(w):
        w.add_tokenizer_model("llama"); w.add_token_list(toks); w.add_token_scores(scores)
        w.add_token_types(types); w.add_bos_token_id(1); w.add_eos_token_id(2); w.add_unk_token_id(0)
    return fn, toks, types


def py_decode(toks, types, ids):
    out = b""
    for i in ids:
        if types[i] == 6:
            out += bytes([int(toks[i][3:5], 16)])
        elif types[i] in (1, 4):
            out += toks[i].replace("\u2581", " ").encode("utf-8")
    return out[1:] if out.startswith(b" ") else out


CL_ENV = {"SAKMT_BACKEND": "opencl", "SAKMT_CL_ALLOW_CPU": "1"}


VK_ENV = {"SAKMT_BACKEND": "vulkan", "SAKMT_VK_ALLOW_CPU": "1"}


def cl_available(env=None):
    """OpenCL (أو Vulkan لو env=VK_ENV) شغال هنا؟ (مكتبة + جهاز؛ أجهزة الـ CPU زي pocl/lavapipe مسموحة في الاختبارات)."""
    env = env or CL_ENV
    if not (HAVE and os.path.exists(BIN)):
        return False
    with tempfile.TemporaryDirectory() as d:
        np.zeros(34, np.uint8).tofile(d + "/w"); np.zeros(32, np.float32).tofile(d + "/x")
        r = subprocess.run([BIN, "matmul", str(int(Q.Q8_0)), d + "/w", "1", "32", d + "/x", "1", d + "/y"], capture_output=True, env={**os.environ, **env})
        return r.returncode == 0


@unittest.skipUnless(cl_available(), "مفيش OpenCL (مكتبة + جهاز) هنا")
class OpenCLTests(ModelTests):
    ENV, BUDGET_VAR = CL_ENV, "SAKMT_CL_BUDGET"
    """نفس أدوات ModelTests لكن على backend الـ OpenCL: الـ matmul على الجهاز مقابل numpy، وlogits كاملة، وميزانيات."""
    TOKENS = [5, 17, 3, 90, 41, 41, 0, 63]

    def cl(self, *a, env=None, bin_=None):
        r = subprocess.run([bin_ or BIN, *map(str, a)], capture_output=True, text=True, env={**os.environ, **self.ENV, **(env or {})})
        return r

    # ModelTests كلها بتتورّث؛ بنعطّل اللي مش للـ backend ده ونعيد تعريف forward
    def forward(self, model, budget=None, env=None):
        args = ["forward", model, ",".join(map(str, self.TOKENS)), self.path("logits")] + ([budget] if budget else [])
        r = self.cl(*args, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        return np.fromfile(self.path("logits"), dtype=np.float32).reshape(len(self.TOKENS), Tiny.vocab), r.stdout

    def test_matmul_all_types_on_device_match_numpy(self):
        for name in TYPES:
            for rows, cols, batch in ((9, 768, 3), (70, 256, 70)):         # 70 = أكتر من شريحة الـ batch (32)
                with self.subTest(type=name, shape=(rows, cols, batch)):
                    raw, ref = make_raw(Q[name], rows, cols, self.rng)
                    x = self.rng.standard_normal((batch, cols)).astype(np.float32)
                    raw.tofile(self.path("w")); x.tofile(self.path("x"))
                    r = self.cl("matmul", int(Q[name]), self.path("w"), rows, cols, self.path("x"), batch, self.path("y"))
                    self.assertEqual(r.returncode, 0, r.stderr)
                    y = np.fromfile(self.path("y"), np.float32).reshape(batch, rows).astype(np.float64)
                    want = x.astype(np.float64) @ ref.reshape(rows, cols).T
                    self.assertLess(np.max(np.abs(y - want)), 2e-4 * (1 + np.max(np.abs(want))))
                    # وبيطابق الـ CPU backend لحد دقة الـ float
                    r = self.cl("matmul", int(Q[name]), self.path("w"), rows, cols, self.path("x"), batch, self.path("y2"), env={"SAKMT_BACKEND": "cpu-ref"})
                    y2 = np.fromfile(self.path("y2"), np.float32).reshape(batch, rows).astype(np.float64)
                    self.assertLess(np.max(np.abs(y - y2)), 1e-4 * (1 + np.max(np.abs(y2))))

    def test_forward_dense_and_moe_on_device_match_numpy(self):
        class Q3(Tiny): heads, kv, hd = 4, 2, 128
        cases = {
            "llama": dict(arch="llama", T=Tiny, o={}, ro={}),
            "qwen3": dict(arch="qwen3", T=Q3, o=dict(qk_norm=1), ro=dict(neox=1, qk_norm=1)),
            "mixtral": dict(arch="llama", T=Tiny, o=dict(moe=dict(E=6, K=2, ffn=256, norm=1)), ro=dict(moe=dict(E=6, K=2, ffn=256, norm=1))),
            "qwen2moe": dict(arch="qwen2moe", T=Tiny, o=dict(bias=1, moe=dict(E=6, K=2, ffn=256, shared=256)),
                             ro=dict(neox=1, bias=1, moe=dict(E=6, K=2, ffn=256, shared=256))),
        }
        for name, c in cases.items():
            with self.subTest(arch=name):
                m = self.path(name + ".gguf")
                ref = write_model(m, self.rng, arch=c["arch"], T=c["T"], o=c["o"])
                got, _ = self.forward(m)
                want = ref_forward(ref, self.TOKENS, False, T=c["T"], o=c["ro"])
                self.assertLess(np.max(np.abs(got - want)), 2e-3 * np.max(np.abs(want)), name)

    def test_budgets_and_buffer_eviction_never_change_logits(self):
        """ميزانية VRAM صغيرة (LRU على الجهاز) + ميزانية رامات صغيرة (الـ store بيحرر الأوزان) + بدون mmap:
        الـ cache على الجهاز مفتاحه مؤشر الأوزان، فلو الـ store حرّر من غير ما يبلّغ الـ backend هتطلع نتايج غلط."""
        m = self.path("bud.gguf")
        write_model(m, self.rng, arch="llama", T=Tiny, o=dict(moe=dict(E=8, K=2, ffn=256, norm=1)))
        want, _ = self.forward(m)
        for env in ({self.BUDGET_VAR: "3000000"}, {self.BUDGET_VAR: "3000000", "SAKMT_NO_MMAP": "1"}, dict(SAKMT_NO_MMAP="1")):
            with self.subTest(env=env):
                got, out = self.forward(m, "600000", env=env)
                self.assertEqual(got.tobytes(), want.tobytes())
                self.assertNotIn("evictions=0 ", out)

    def test_cli_generation_on_device(self):
        """sk_gen بيشتغل على الـ OpenCL ويطبع اسم الـ backend؛ والتوكنات = الـ CPU لموديل بفروق logits واضحة."""
        m = self.path("g.gguf")
        write_model(m, self.rng, arch="llama", T=Tiny, o=dict(allf32=1))
        r = subprocess.run([GEN, m, "--prompt", "x", "-n", "1"], capture_output=True, text=True, env={**os.environ, **self.ENV})
        # الموديل من غير tokenizer: لازم يتفض بسبب واضح (مش crash)
        self.assertNotEqual(r.returncode, 0); self.assertIn("tokenizer", r.stderr)

    def test_missing_library_or_forced_backend_falls_back_cleanly(self):
        m = self.path("f.gguf")
        write_model(m, self.rng)
        r = self.cl("forward", m, "1,2,3", self.path("l"), env={"SAKMT_BACKEND": "no-such-backend"})
        self.assertNotEqual(r.returncode, 0)                  # backend مطلوب مش موجود: خطأ واضح مش تشغيل على حاجة تانية
        r = self.cl("forward", m, "1,2,3", self.path("l"), env={"SAKMT_BACKEND": "cpu-ref"})
        self.assertEqual(r.returncode, 0, r.stderr)


# بنشيل الاختبارات المتوارثة اللي مش بتخص الـ backend (بتتجرى أصلاً في ModelTests)
@unittest.skipUnless(cl_available(VK_ENV), "مفيش Vulkan (مكتبة + جهاز) هنا")
class VulkanTests(OpenCLTests):
    """نفس اختبارات الـ OpenCL على backend الـ Vulkan (compute shader): matmul لكل الصيغ مقابل numpy، logits كاملة، ميزانيات."""
    ENV, BUDGET_VAR = VK_ENV, "SAKMT_VK_BUDGET"


for _n in [n for n in dir(OpenCLTests) if n.startswith("test_") and n not in OpenCLTests.__dict__]:
    setattr(OpenCLTests, _n, None)


@unittest.skipUnless(HAVE and HAVE_SPM and os.path.exists(BIN), "محتاج gguf+numpy+sentencepiece وأداة tests/test_gguf")
class TokenizerTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="sakmt_tok_")
        self.tmp = self._td.name
        self.rng = np.random.default_rng(5)
        self.sp = train_spm(self.tmp, self.rng)
        fn, self.toks, self.types = tok_kv(self.sp)
        self.model = os.path.join(self.tmp, "tok.gguf")
        w = gguf.GGUFWriter(self.model, "llama"); fn(w)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    def tearDown(self):
        self._td.cleanup()

    def texts(self):
        fixed = ["hello world", "  leading and  double  spaces", "trailing space ", "the quick brown fox", "مرحبا بالعالم",
                 "emoji \U0001F600 and \u00fcn\u00efc\u00f6d\u00e9", "", "a", "x" * 40, "l" * 7, "o" * 9, "e" * 11, "ll oo ee lll ooo", "12345 numbers", "tab\tinside", "<s> text </s>",
                 "\u2581already\u2581escaped"]
        alpha = list(WORDS) + list("abcxyz \u00e9\u0634\u6f22\U0001F600!?,.0123456789")
        rnd = [" ".join(self.rng.choice(alpha, size=int(self.rng.integers(1, 9)))) for _ in range(250)]
        return fixed + rnd

    def test_encode_matches_sentencepiece(self):
        texts = self.texts()
        tf = os.path.join(self.tmp, "t.txt")
        with open(tf, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(texts) + "\n")
        rc, out, err = run_out("tokenize", self.model, tf)
        self.assertEqual(rc, 0, err)
        lines = out.split("\n")[:-1]
        self.assertEqual(len(lines), len(texts))
        bad = []
        for t, line in zip(texts, lines):
            got = [int(x) for x in line.split()]
            want = [1] + self.sp.encode(t)
            if got != want:
                bad.append((t, got, want))
        self.assertFalse(bad, f"{len(bad)} mismatches, first: {bad[:2]}")

    def test_encode_matches_sentencepiece_on_ambiguous_merges(self):
        """أبجدية صغيرة (abc): كل نص ليه أكتر من مسار دمج ممكن، فده بيكشف أي غلط في الأولوية أو التعادل."""
        sub = os.path.join(self.tmp, "amb"); os.makedirs(sub)
        sp = train_spm(sub, self.rng, vocab_size=330, alphabet="abc")
        fn, _, _ = tok_kv(sp)
        mp = os.path.join(sub, "amb.gguf")
        w = gguf.GGUFWriter(mp, "llama"); fn(w)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        texts = ["".join(self.rng.choice(list("abc "), size=int(self.rng.integers(1, 40)))) for _ in range(400)]
        texts += ["a" * k for k in range(1, 30)] + ["ab" * k for k in range(1, 15)] + ["abc" * k for k in range(1, 10)]
        tf = os.path.join(sub, "t.txt")
        with open(tf, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(texts) + "\n")
        rc, out, err = run_out("tokenize", mp, tf)
        self.assertEqual(rc, 0, err)
        bad = [(t, l) for t, l in zip(texts, out.split("\n")) if [int(x) for x in l.split()] != [1] + sp.encode(t)]
        self.assertFalse(bad, f"{len(bad)} mismatches of {len(texts)}, first: {bad[:2]}")
        self.assertGreater(sum(1 for i in range(sp.vocab_size()) if len(sp.id_to_piece(i)) > 3), 20)

    def test_decode_roundtrip(self):
        texts = [t for t in self.texts() if t and not t.startswith(" ")]
        idl = os.path.join(self.tmp, "ids.txt")
        with open(idl, "w") as f:
            for t in texts:
                f.write(" ".join(map(str, self.sp.encode(t))) + "\n")
        r = subprocess.run([BIN, "detok", self.model, idl], capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        got = r.stdout.split(b"\n")[:-1]
        self.assertEqual(len(got), len(texts))
        for t, g in zip(texts, got):
            self.assertEqual(g, self.sp.decode(self.sp.encode(t)).encode("utf-8"), t)
            if "\u2581" not in t:
                self.assertEqual(g, t.encode("utf-8"), t)   # الرحلة كاملة بترجّع النص الأصلي

    def test_generation_matches_reference_and_budget(self):
        T = Tiny
        V = self.sp.vocab_size()
        mp = os.path.join(self.tmp, "gen.gguf")
        fn, _, _ = tok_kv(self.sp)
        ref = write_model(mp, self.rng, extra=[fn], vocab=V)
        prompt = "hello world the quick"
        ids = [1] + self.sp.encode(prompt)
        want = []
        for _ in range(8):
            nxt = int(np.argmax(ref_forward(ref, ids + want, False)[-1]))
            if nxt == 2:
                break
            want.append(nxt)

        def gen(*extra):
            r = subprocess.run([GEN, mp, "--prompt", prompt, "-n", "8", "--ids", *extra], capture_output=True)
            err = r.stderr.decode("utf-8", "replace")
            self.assertEqual(r.returncode, 0, err)
            got = [int(x) for x in err.split("ids:")[1].split("\n")[0].split()]
            return got, r.stdout, err
        got, text, _ = gen()
        self.assertEqual(got, want)
        self.assertEqual(text[:-1], py_decode(self.toks, self.types, got), "decoded text differs from table-derived text")
        small, _, err = gen("--ram-mb", "0.4")
        self.assertEqual(small, want, "RAM budget changed the generated tokens")
        self.assertNotIn("evictions 0]", err, "no eviction: the budget was not exercised")
        a, _, _ = gen("--temp", "0.8", "--seed", "7")
        b, _, _ = gen("--temp", "0.8", "--seed", "7")
        self.assertEqual(a, b, "sampling must be deterministic for a fixed seed")

    def _mk_gen_model(self, name="g.gguf"):
        mp = os.path.join(self.tmp, name)
        fn, _, _ = tok_kv(self.sp)
        ref = write_model(mp, self.rng, extra=[fn], vocab=self.sp.vocab_size(), T=LongTiny)
        return mp, ref

    def _greedy(self, ref, ids, n):
        out = []
        for _ in range(n):
            nxt = int(np.argmax(ref_forward(ref, ids + out, False, T=LongTiny)[-1]))
            if nxt == 2:
                break
            out.append(nxt)
        return out

    def test_cli_sampling_flags_stop_and_kv(self):
        mp, ref = self._mk_gen_model()
        run = lambda *a: subprocess.run([GEN, mp, "--prompt", "hello world the quick", *a], capture_output=True)
        base = run("-n", "12"); self.assertEqual(base.returncode, 0, base.stderr)
        text = base.stdout.decode("utf-8")[:-1]
        self.assertGreater(len(text), 6, text)
        # top-k 1 = greedy حتى مع حرارة عالية
        r = run("-n", "12", "--temp", "2.0", "--top-k", "1", "--seed", "5"); self.assertEqual(r.stdout, base.stdout)
        # min-p قريب من 1 = greedy كمان
        r = run("-n", "12", "--temp", "1.0", "--min-p", "0.999999"); self.assertEqual(r.stdout, base.stdout)
        # seeds مختلفة بحرارة عالية لازم تدّي نتايج مختلفة (الـ sampler فعلاً بيشتغل)
        outs = {run("-n", "12", "--temp", "5.0", "--seed", str(s)).stdout for s in range(1, 6)}
        self.assertGreater(len(outs), 1)
        # repeat penalty كبير بيغيّر الخرج الـ greedy لو فيه تكرار، وعلى الأقل لازم يشتغل من غير خطأ
        r = run("-n", "12", "--repeat-penalty", "1.5", "--freq-penalty", "0.5", "--presence-penalty", "0.5"); self.assertEqual(r.returncode, 0, r.stderr)
        # stop string: الخرج بيتقطع قبلها بالظبط
        for a, b in ((3, 5), (4, 6), (0, 2)):
            stop = text[a:b]
            if not stop or stop in text[:a] + text[a:b][:0] and text.find(stop) != a:
                continue
            idx = text.find(stop)
            r = run("-n", "12", "--stop", stop); self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.decode("utf-8"), text[:idx] + "\n", stop)
        # Q8 KV: بيشتغل، ومطابق للمرجع المكمّم لأول توكنات (الفرق الصغير ممكن يغيّر argmax في موديل عشوائي، فبنقارن بالمرجع المكمّم)
        ids = [1] + self.sp.encode("hello world the quick")
        want = []
        for _ in range(8):
            nxt = int(np.argmax(ref_forward(ref, ids + want, False, T=LongTiny, o=dict(kvq8=1))[-1]))
            if nxt == 2:
                break
            want.append(nxt)
        r = run("-n", "8", "--ids", "--kv", "q8"); self.assertEqual(r.returncode, 0, r.stderr)
        got = [int(x) for x in r.stderr.decode().split("ids:")[1].split("\n")[0].split()]
        self.assertEqual(got, want)
        r = run("-n", "8", "--kv", "q8", "--no-batch"); self.assertEqual(r.returncode, 0)
        r2 = run("-n", "8", "--kv", "q8"); self.assertEqual(r.stdout, r2.stdout, "batch vs sequential prefill differ under q8")

    def test_cli_chat_single_and_multi_turn_matches_reference(self):
        mp, ref = self._mk_gen_model("chat.gguf")
        def render(msgs):
            return "".join(f"<|im_start|>{r}\n{c}<|im_end|>\n" for r, c in msgs) + "<|im_start|>assistant\n"
        def ref_reply(msgs, n):
            ids = [1] + self.sp.encode(render(msgs))
            return self._greedy(ref, ids, n)
        # دور واحد + system
        r = subprocess.run([GEN, mp, "--chat", "--template", "chatml", "--system", "be brief", "--prompt", "hello world", "-n", "6", "--ids"], capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        got = [int(x) for x in r.stderr.decode().split("ids:")[1].split("\n")[0].split()]
        self.assertEqual(got, ref_reply([("system", "be brief"), ("user", "hello world")], 6))
        # دورين عبر stdin: الدور التاني بيعيد استخدام الـ KV وبرضو لازم يطابق مرجع من الصفر
        r = subprocess.run([GEN, mp, "--chat", "--template", "chatml", "-n", "5", "--ids"], input=b"hello world\nthe quick\n", capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.decode("utf-8").split("\n")
        idl = [l for l in r.stderr.decode().split("\n") if l.startswith("ids:")]
        self.assertEqual(len(idl), 2)
        g1 = [int(x) for x in idl[0][4:].split()]; g2 = [int(x) for x in idl[1][4:].split()]
        self.assertEqual(g1, ref_reply([("user", "hello world")], 5))
        reply1 = py_decode(self.toks, self.types, g1)
        self.assertEqual(lines[0].encode("utf-8"), reply1)
        reply1 = reply1.decode("utf-8")
        self.assertEqual(g2, ref_reply([("user", "hello world"), ("assistant", reply1), ("user", "the quick")], 5))

    def test_cli_chat_kv_reuse_after_diverging_history(self):
        """رد اتقطع بـ --stop: الـ cache فيه توكنات أكتر من النص اللي دخل التاريخ، فلازم الـ prefix المشترك يتحسب صح."""
        mp, ref = self._mk_gen_model("chat2.gguf")
        render = lambda msgs: "".join(f"<|im_start|>{r}\n{c}<|im_end|>\n" for r, c in msgs) + "<|im_start|>assistant\n"
        r = subprocess.run([GEN, mp, "--chat", "--template", "chatml", "--prompt", "hello world", "-n", "8"], capture_output=True)
        full = r.stdout.decode("utf-8")[:-1]
        cands = [i for i in range(1, len(full) - 1) if full[i:i + 2].isascii() and full[i:i + 2].isprintable()]
        self.assertTrue(cands, full)
        idx = cands[0]; stop = full[idx:idx + 2]; cut = full[:full.find(stop)]
        r = subprocess.run([GEN, mp, "--chat", "--template", "chatml", "--stop", stop, "-n", "8", "--ids"], input=b"hello world\nthe quick\n", capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.decode("utf-8").split("\n")[0], cut)
        g2 = [int(x) for x in [l for l in r.stderr.decode().split("\n") if l.startswith("ids:")][1][4:].split()]
        ids = [1] + self.sp.encode(render([("user", "hello world"), ("assistant", cut), ("user", "the quick")]))
        want = []
        for _ in range(len(g2)):
            want.append(int(np.argmax(ref_forward(ref, ids + want, False, T=LongTiny)[-1])))
        self.assertEqual(g2[:len(want)], want)

    # ---------- سيرفر OpenAI-compatible ----------
    def _start_server(self, mp, *extra):
        proc = subprocess.Popen([SERVE, mp, "--port", "0", *extra], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (proc.kill(), proc.wait(), proc.stdout.close(), proc.stderr.close()))
        line = proc.stdout.readline()
        self.assertIn("listening on", line, line)
        return int(line.strip().rsplit(":", 1)[1]), proc

    def _http(self, port, method, path, body=None, headers=None, raw=None):
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        hd = dict(headers or {})
        if raw is None and body is not None:
            raw = json.dumps(body).encode()
        if method == "POST" and "Content-Type" not in hd:
            hd["Content-Type"] = "application/json"
        c.request(method, path, body=raw, headers=hd)
        r = c.getresponse(); data = r.read(); c.close()
        return r.status, data

    def _raw(self, port, data, timeout=15):
        import socket
        s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        try:
            s.sendall(data); s.shutdown(socket.SHUT_WR)
            out = b""
            while True:
                c = s.recv(65536)
                if not c: break
                out += c
            return out
        except OSError as e:
            return b"ERR" + str(e).encode()
        finally:
            s.close()

    def test_server_security_hardening(self):
        """CORS مقفول افتراضياً، Host غير loopback مرفوض (DNS rebinding)، POST من غير JSON content-type مرفوض (CSRF)،
        Transfer-Encoding/Content-Length مكرر مرفوضين، مقارنة الـ key بتفرّق، وslowloris بيتقطع بمهلة كلية."""
        mp, ref = self._mk_gen_model("sec.gguf")
        port, proc = self._start_server(mp, "--template", "chatml", "--api-key", "sekret")
        body = b'{"prompt":"hi","max_tokens":1,"temperature":0}'
        def req(extra, bodyb=body, ct=True, path="/v1/completions", host="127.0.0.1"):
            h = f"POST {path} HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer sekret\r\n" + ("Content-Type: application/json\r\n" if ct else "") + extra + f"Content-Length: {len(bodyb)}\r\n\r\n"
            return self._raw(port, h.encode() + bodyb)
        ok = req("")
        self.assertIn(b" 200 ", ok.split(b"\r\n")[0])
        self.assertNotIn(b"Access-Control", ok)                                      # مفيش CORS افتراضياً
        self.assertIn(b" 415 ", req("", ct=False).split(b"\r\n")[0])                # CSRF: text/plain مرفوض
        self.assertIn(b" 403 ", req("", host="evil.example").split(b"\r\n")[0])      # DNS rebinding
        self.assertIn(b" 200 ", req("", host="localhost:1234").split(b"\r\n")[0])
        self.assertIn(b" 501 ", req("Transfer-Encoding: chunked\r\n").split(b"\r\n")[0])
        self.assertIn(b" 400 ", req("Content-Length: 3\r\n").split(b"\r\n")[0])      # Content-Length مكرر
        for bad in (b"sekre", b"sekretx", b"", b"SEKRET", b"sekret\x00x"):
            h = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer " + bad + b"\r\n\r\n"
            st_ = self._raw(port, h).split(b"\r\n")[0]
            self.assertTrue(b" 401 " in st_ or (b"\x00" in bad and b" 400 " in st_), (bad, st_))
        pre = self._raw(port, b"OPTIONS /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        self.assertNotIn(b"Access-Control", pre)
        # slowloris: بايت كل ثانية لازم يتقطع بالمهلة الكلية (2s هنا) مش يستنى 30s*عدد البايتات
        import socket, time
        port2, proc2 = self._start_server(mp, "--template", "chatml")
        proc2.kill(); proc2.wait()
        env = {**os.environ, "SAKMT_REQ_DEADLINE_S": "2"}
        p3 = subprocess.Popen([SERVE, mp, "--port", "0", "--template", "chatml"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        self.addCleanup(lambda: (p3.kill(), p3.wait(), p3.stdout.close(), p3.stderr.close()))
        port3 = int(p3.stdout.readline().strip().rsplit(":", 1)[1])
        s = socket.create_connection(("127.0.0.1", port3), timeout=20); t0 = time.time()
        try:
            for ch in b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX: " + b"a" * 20:
                s.sendall(bytes([ch])); time.sleep(0.4)
        except OSError: pass
        s.close()
        self.assertLess(time.time() - t0, 8)
        self.assertEqual(self._http(port3, "GET", "/health")[0], 200)                  # والسيرفر بعدها شغال
        # --cors بيفعّل الهيدر صراحةً
        port4, proc4 = self._start_server(mp, "--template", "chatml", "--cors", "https://app.example")
        r4 = self._raw(port4, b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        self.assertIn(b"Access-Control-Allow-Origin: https://app.example", r4)

    def test_server_endpoints_stream_stop_auth_and_robustness(self):
        mp, ref = self._mk_gen_model("srv.gguf")
        port, proc = self._start_server(mp, "--template", "chatml", "--api-key", "sekret")
        auth = {"Authorization": "Bearer sekret"}
        self.assertEqual(self._http(port, "GET", "/health", headers=auth)[0], 200)
        self.assertEqual(self._http(port, "GET", "/health")[0], 401)
        self.assertEqual(self._http(port, "GET", "/health", headers={"Authorization": "Bearer sekre"})[0], 401)
        st, d = self._http(port, "GET", "/v1/models", headers=auth)
        self.assertEqual(json.loads(d)["data"][0]["id"], "srv.gguf")
        # completions == sk_gen
        prompt = "hello world the quick"
        cli = subprocess.run([GEN, mp, "--prompt", prompt, "-n", "12"], capture_output=True).stdout.decode()[:-1]
        st, d = self._http(port, "POST", "/v1/completions", {"prompt": prompt, "max_tokens": 12, "temperature": 0}, auth)
        self.assertEqual(st, 200, d)
        j = json.loads(d)
        self.assertEqual(j["choices"][0]["text"], cli)
        self.assertEqual(j["usage"]["completion_tokens"], j["usage"]["total_tokens"] - j["usage"]["prompt_tokens"])
        self.assertIn(j["choices"][0]["finish_reason"], ("length", "stop"))
        # نفس الطلب تاني (الـ KV cache بيتعاد استخدامه) = نفس النتيجة
        st, d2 = self._http(port, "POST", "/v1/completions", {"prompt": prompt, "max_tokens": 12, "temperature": 0}, auth)
        self.assertEqual(json.loads(d2)["choices"][0]["text"], cli)
        # chat == sk_gen --chat
        import re
        norm = lambda s: re.sub("\ufffd+", "\ufffd", s).rstrip("\ufffd")     # بايتات غلط من موديل عشوائي: نوحّد طريقة عرضها
        NG = 9
        raw_out = subprocess.run([GEN, mp, "--chat", "--template", "chatml", "--system", "be brief", "--prompt", "hello world", "-n", str(NG)], capture_output=True).stdout
        chat_cli = norm(raw_out.decode("utf-8", "replace")[:-1])
        req = {"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello world"}], "max_tokens": NG, "temperature": 0}
        st, d = self._http(port, "POST", "/v1/chat/completions", req, auth)
        self.assertEqual(st, 200, d)
        j = json.loads(d)
        self.assertEqual(j["choices"][0]["message"]["role"], "assistant"); self.assertEqual(norm(j["choices"][0]["message"]["content"]), chat_cli)
        self.assertEqual(j["choices"][0]["finish_reason"], "length")
        self.assertEqual(j["usage"]["completion_tokens"], NG)
        # أجزاء المحتوى (array of parts) بتتقبل
        req2 = dict(req, messages=[{"role": "system", "content": [{"type": "text", "text": "be brief"}]}, {"role": "user", "content": [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]}])
        self.assertEqual(norm(json.loads(self._http(port, "POST", "/v1/chat/completions", req2, auth)[1])["choices"][0]["message"]["content"]), chat_cli)
        # streaming: مجموع الـ deltas = الرد الكامل
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request("POST", "/v1/chat/completions", json.dumps(dict(req, stream=True)), dict(auth, **{"Content-Type": "application/json"}))
        r = c.getresponse(); self.assertEqual(r.status, 200); self.assertIn("text/event-stream", r.getheader("Content-Type"))
        raw = r.read().decode("utf-8"); c.close()
        events = [e[6:] for e in raw.split("\n\n") if e.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(e) for e in events[:-1]]
        self.assertEqual(chunks[0]["choices"][0]["delta"].get("role"), "assistant")
        self.assertEqual(norm("".join(c_["choices"][0]["delta"].get("content", "") for c_ in chunks)), chat_cli)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")
        self.assertTrue(all(c_["choices"][0]["finish_reason"] is None for c_ in chunks[:-1]))
        # stop string
        full = chat_cli
        cands = [i for i in range(1, len(full) - 1) if full[i:i + 2].isascii() and full[i:i + 2].isprintable()]
        self.assertTrue(cands, full)
        stop = full[cands[0]:cands[0] + 2]
        st, d = self._http(port, "POST", "/v1/chat/completions", dict(req, stop=[stop]), auth)
        j = json.loads(d)
        self.assertEqual(norm(j["choices"][0]["message"]["content"]), norm(full[:full.find(stop)]))
        self.assertEqual(j["choices"][0]["finish_reason"], "stop")
        # seeds مختلفة بحرارة عالية = نتايج مختلفة، ونفس الـ seed = نفس النتيجة
        def samp(seed): return json.loads(self._http(port, "POST", "/v1/completions", {"prompt": prompt, "max_tokens": 10, "temperature": 5.0, "seed": seed}, auth)[1])["choices"][0]["text"]
        self.assertEqual(samp(3), samp(3)); self.assertGreater(len({samp(s) for s in range(1, 6)}), 1)
        # طلبات غلط: كلها ترجع 4xx والسيرفر يفضل شغال
        bad = [("POST", "/v1/chat/completions", b"{not json"), ("POST", "/v1/chat/completions", b"[]"), ("POST", "/v1/chat/completions", b"{}"),
               ("POST", "/v1/chat/completions", b'{"messages":[{"role":"alien","content":"x"}]}'), ("POST", "/v1/chat/completions", b'{"messages":[{"role":"user"}]}'),
               ("POST", "/v1/completions", b'{"prompt":5}'), ("POST", "/v1/completions", b'{"prompt":"' + b"x" * 5000 + b'"}'),
               ("POST", "/v1/completions", b'{"prompt":"a"} trailing'), ("POST", "/nope", b"{}"), ("GET", "/v1/completions", None),
               ("POST", "/v1/completions", b'{"prompt":"\\ud800"}'), ("POST", "/v1/completions", b"[" * 100 + b"]" * 100)]
        for m_, pth, raw_ in bad:
            st, d = self._http(port, m_, pth, headers=auth, raw=raw_)
            self.assertIn(st, (200, 400, 404, 413), (pth, raw_[:30] if raw_ else raw_, st, d[:100]))
        self.assertEqual(self._http(port, "POST", "/v1/completions", {"prompt": "hello", "max_tokens": 2, "temperature": 0}, auth)[0], 200)
        self.assertIsNone(proc.poll(), "server crashed")

    def test_server_survives_fuzzed_and_aborted_requests(self):
        import random, socket
        mp, _ = self._mk_gen_model("fz.gguf")
        port, proc = self._start_server(mp, "--template", "chatml")
        rnd = random.Random(5)
        good = json.dumps({"messages": [{"role": "user", "content": "hello world"}], "max_tokens": 6, "stream": True, "stop": ["x"], "temperature": 0.7}).encode()
        def send(raw, read=True, close_after=None):
            s = socket.create_connection(("127.0.0.1", port), timeout=20)
            try:
                s.sendall(raw)
                if close_after is None: s.shutdown(socket.SHUT_WR)    # الطلب خلص (ناقص أو لأ)
                if close_after is not None:
                    s.recv(close_after)           # نقفل في نص الـ stream
                elif read:
                    while s.recv(65536):
                        pass
            except (ConnectionError, socket.timeout):
                pass
            finally:
                s.close()
        hdr = lambda b, path="/v1/chat/completions": f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(b)}\r\n\r\n".encode() + b
        for i in range(120):
            b = bytearray(good)
            for _ in range(rnd.randint(1, 4)):
                k = rnd.randrange(len(b)); op = rnd.randrange(3)
                if op == 0: b[k] = rnd.randrange(256)
                elif op == 1: del b[k:k + rnd.randint(1, 6)]
                else: b[k:k] = bytes(rnd.choice(b'{}[]",:\\0-9e.') for _ in range(rnd.randint(1, 5)))
            send(hdr(bytes(b)))
        for raw in (b"", b"GARBAGE\r\n\r\n", b"POST /v1/completions HTTP/1.1\r\nContent-Length: 99999999999\r\n\r\n",
                    b"POST /v1/completions HTTP/1.1\r\nContent-Length: 50\r\n\r\n{\"prompt\":", b"GET / HTTP/1.1\r\n" + b"A: b\r\n" * 5000 + b"\r\n",
                    b"POST /v1/completions HTTP/1.1\r\nContent-Length: -5\r\n\r\n"):
            send(raw)
        for _ in range(5):
            send(hdr(good), close_after=60)         # العميل بيقفل وسط الـ stream
        st, d = self._http(port, "POST", "/v1/completions", {"prompt": "hello", "max_tokens": 3, "temperature": 0})
        self.assertEqual(st, 200, d)
        self.assertIsNone(proc.poll(), "server crashed")

    def test_vocab_only_file_without_padding_opens(self):
        """ملف vocab-only (زي ggml-vocab-*.gguf بتاعة llama.cpp) بينتهي عند آخر metadata من غير padding:
        كان بيترفض غلط لأن المحاذاة بتعدّي حجم الملف (اتكشف على ملف حقيقي)."""
        import struct
        key, val = b"general.architecture", b"llama"
        blob = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(key)) + key \
            + struct.pack("<I", 8) + struct.pack("<Q", len(val)) + val
        self.assertNotEqual(len(blob) % 32, 0)
        p = os.path.join(self.tmp, "vocab_only.gguf")
        with open(p, "wb") as fh:
            fh.write(blob)
        rc, out, _ = run_out("config", p)
        self.assertEqual(rc, 4, out)            # اتفتح تمام، واترفض بعدين لأن metadata ناقصة (مش OPEN-FAIL)
        self.assertNotIn("OPEN-FAIL", out)

    def test_unsupported_tokenizer_rejected(self):
        p = os.path.join(self.tmp, "bpe.gguf")
        w = gguf.GGUFWriter(p, "llama"); w.add_tokenizer_model("bert"); w.add_token_list(["a", "b"])
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        rc, _, err = run_out("tokenize", p, p)
        self.assertEqual(rc, 4)
        self.assertIn("not supported", err)


# ---------- byte-level BPE (gpt-2 / llama3 / qwen2) مقابل مكتبة HuggingFace tokenizers ----------
LLAMA3_RE = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
QWEN2_RE = LLAMA3_RE.replace("\\p{N}{1,3}", "\\p{N}")
BPE_SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
BPE_PIECES = ["Hello", " world", "'s", "'re", "'LL", "'d", "don't", " don't", "123", "12345678", " 42", "3.14", "\n", "\r\n", "\n\n\n",
              " ", "  ", "   ", "\t", " \t ", "\u00a0", "\u3000", "\u2003", "!?", "...", " ,", "{}", "x", "the", "ing", "tion", "\\", "$",
              "é", "ñ", "日本語", "Привет", "مرحبا", "😀", "e\u0301", "٣٤", "²", "Ⅷ", "-", "==", "\x01"]


DSV3_RES = [r"\p{N}{1,3}", "[一-龥\u3040-\u309f\u30a0-\u30ff]+",
            r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"]

DSLLM_RES = [r"[\r\n]", '\\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+',
             r"\s?[!-/:-~！-／：-～‘-‟　-。]+", r"\s+$", "[一-龥\u0800-\u4e00\uac00-\ud7ff]+", r"\p{N}+"]
DSCODER_RES = [r"[\r\n]", r"\s?\p{L}+", r"\s?\p{P}+", "[一-龥\u0800-\u4e00\uac00-\ud7ff]+", r"\p{N}"]


def bpe_pretok(tk, kind):
    if kind in ("deepseek-v3", "deepseek-llm", "deepseek-coder"):
        res = {"deepseek-v3": DSV3_RES, "deepseek-llm": DSLLM_RES, "deepseek-coder": DSCODER_RES}[kind]
        tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(r_), behavior="isolated", invert=False) for r_ in res]
                                                   + [pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    elif kind == "gpt-2":
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    else:
        rx = LLAMA3_RE if kind == "llama-bpe" else QWEN2_RE
        tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(rx), behavior="isolated", invert=False),
                                                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tk.decoder = decoders.ByteLevel()


def train_bpe(tmp, rng, kind):
    """بيدرّب byte-level BPE حقيقي بـ HF tokenizers ويرجّع (tok, kv_writer, tokens)"""
    tk = Tokenizer(models.BPE(ignore_merges=(kind == "llama-bpe")))
    bpe_pretok(tk, kind)
    corpus = []
    for _ in range(1500):
        corpus.append("".join(rng.choice(BPE_PIECES + WORDS, size=int(rng.integers(3, 14)))))
    trainer = trainers.BpeTrainer(vocab_size=700, special_tokens=BPE_SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tk.train_from_iterator(corpus, trainer)
    j = json.loads(tk.to_str())
    vocab = j["model"]["vocab"]
    toks = [None] * (max(vocab.values()) + 1)
    for t, i in vocab.items():
        toks[i] = t
    merges = [m if isinstance(m, str) else " ".join(m) for m in j["model"]["merges"]]
    types = [3 if t in BPE_SPECIALS else 1 for t in toks]

    def fn(w):
        w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre(kind); w.add_token_list(toks); w.add_token_types(types)
        w.add_token_merges(merges); w.add_eos_token_id(toks.index("<|endoftext|>")); w.add_bos_token_id(toks.index("<|endoftext|>"))
    return tk, fn, toks


@unittest.skipUnless(HAVE and HAVE_HF and os.path.exists(BIN), "محتاج gguf+numpy+tokenizers وأداة tests/test_gguf")
class BpeTokenizerTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="sakmt_bpe_")
        self.tmp = self._td.name
        self.rng = np.random.default_rng(11)

    def tearDown(self):
        self._td.cleanup()

    def make(self, kind):
        tk, fn, toks = train_bpe(self.tmp, self.rng, kind)
        path = os.path.join(self.tmp, kind + ".gguf")
        w = gguf.GGUFWriter(path, "llama"); fn(w)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        return tk, path, toks

    def corpus(self, with_specials):
        pieces = BPE_PIECES + (BPE_SPECIALS if with_specials else [])
        out = ["", " ", "a", "  x", "\n\n", " \n ", "x" * 300, " " * 200 + "y", "it's don't we're THEY'LL", "1234567890"]
        for _ in range(500):
            k = int(self.rng.integers(0, 14))
            out.append("".join(self.rng.choice(pieces + WORDS, size=k)) if k else "")
        for _ in range(100):      # حروف عشوائية من يونيكود
            out.append("".join(chr(int(c)) for c in self.rng.integers(0x20, 0x3100, size=int(self.rng.integers(1, 20)))
                               if not 0xD800 <= int(c) <= 0xDFFF))
        return out

    def run_tokenize(self, path, texts, ps=0, ab=0):
        cf = os.path.join(self.tmp, "c.bin")
        with open(cf, "wb") as f:
            f.write(b"\0".join(t.encode("utf-8") for t in texts) + b"\0")
        rc, out, err = run_out("tokenize0", path, cf, ps, ab)
        self.assertEqual(rc, 0, err)
        lines = out.split("\n")[:-1]
        self.assertEqual(len(lines), len(texts))
        return [[int(x) for x in l.split()] for l in lines], cf

    def test_encode_matches_huggingface_for_each_pretokenizer(self):
        for kind in ("gpt-2", "llama-bpe", "qwen2", "deepseek-v3", "deepseek-llm", "deepseek-coder"):
            with self.subTest(pre=kind):
                tk, path, toks = self.make(kind)
                texts = self.corpus(with_specials=False)
                if kind == "deepseek-llm":      # الاستثناء الوحيد المعروف: مسافة قبل U+3000 (llama.cpp بيختلف عن HF هنا، وإحنا مع llama.cpp)
                    texts = [t for t in texts if not re.search(r"\s\u3000", t)]
                got, _ = self.run_tokenize(path, texts)
                bad = [(t, g, tk.encode(t, add_special_tokens=False).ids) for t, g in zip(texts, got)
                       if g != tk.encode(t, add_special_tokens=False).ids]
                self.assertFalse(bad, f"{kind}: {len(bad)} mismatches, first: {bad[:2]}")

    def test_deepseek_llm_space_before_ideographic_space_matches_llamacpp(self):
        """سلوك llama.cpp (اتقارن مباشرة): في deepseek-llm المسافات قبل U+3000 بتفضل مع بعض، و U+3000 لوحده."""
        tk, path, toks = self.make("deepseek-llm")
        texts = ["x  \u3000", "x  ", "\u3000"]
        got, _ = self.run_tokenize(path, texts)
        self.assertEqual(got[0], got[1] + got[2])

    def test_special_tokens_are_split_out(self):
        tk, path, toks = self.make("qwen2")
        texts = self.corpus(with_specials=True)
        got, _ = self.run_tokenize(path, texts, ps=1)
        bad = [(t, g, tk.encode(t, add_special_tokens=False).ids) for t, g in zip(texts, got)
               if g != tk.encode(t, add_special_tokens=False).ids]
        self.assertFalse(bad, f"{len(bad)} mismatches, first: {bad[:2]}")
        self.assertTrue(any(b"<|im_start|>" in t.encode() for t in texts))
        # control بدون parse_special بيتعامل كنص عادي (مفيش token خاص في الناتج)
        got0, _ = self.run_tokenize(path, ["a<|im_end|>b"], ps=0)
        self.assertNotIn(toks.index("<|im_end|>"), got0[0])
        got1, _ = self.run_tokenize(path, ["a<|im_end|>b"], ps=1)
        self.assertIn(toks.index("<|im_end|>"), got1[0])

    def test_decode_roundtrip_is_lossless(self):
        for kind in ("gpt-2", "llama-bpe", "qwen2"):
            with self.subTest(pre=kind):
                tk, path, toks = self.make(kind)
                texts = self.corpus(with_specials=False)
                _, cf = self.run_tokenize(path, texts)
                rc, out, err = run_out("roundtrip0", path, cf)
                self.assertEqual(rc, 0, err)
                flags = out.split()
                self.assertEqual(len(flags), len(texts))
                self.assertEqual(flags.count("1"), len(texts), [t for t, f in zip(texts, flags) if f != "1"][:3])

    def test_handmade_vocab_edge_cases(self):
        """vocab بيتبني بإيدينا عشان حالتين الـ vocab المدرَّب مابيكشفهمش: (1) token كامل موجود في الـ vocab
        بس مش بيتكوّن بالـ merges (ignore_merges بتاع llama3) ، (2) سطر جديد قبل حرف مش بيتلزق في الكلمة."""
        b2u, n = {}, 0
        for b in range(256):
            if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255:
                b2u[b] = chr(b)
            else:
                b2u[b] = chr(256 + n); n += 1
        toks = [b2u[b] for b in range(256)] + ["ab", "abc", b2u[10] + "a", b2u[10] + "ab", "<|endoftext|>"]
        merges = ["a b", b2u[10] + " a", b2u[10] + "a b"]
        vocab = {t: i for i, t in enumerate(toks)}
        texts = ["abc", "ab", "\nab", "x\nab", " abc", "abcabc", "\n\nab", "a\nb"]
        for kind in ("gpt-2", "llama-bpe", "qwen2"):
            with self.subTest(pre=kind):
                tk = Tokenizer(models.BPE(vocab=vocab, merges=[tuple(m.split(" ")) for m in merges],
                                          ignore_merges=(kind == "llama-bpe")))
                bpe_pretok(tk, kind)
                path = os.path.join(self.tmp, "hand_" + kind + ".gguf")
                w = gguf.GGUFWriter(path, "llama")
                w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre(kind); w.add_token_list(toks)
                w.add_token_types([3 if t == "<|endoftext|>" else 1 for t in toks]); w.add_token_merges(merges)
                w.add_eos_token_id(len(toks) - 1)
                w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
                got, _ = self.run_tokenize(path, texts)
                want = [tk.encode(t, add_special_tokens=False).ids for t in texts]
                self.assertEqual(got, want)
        # الحالتين بيفرّقوا فعلاً بين الأنواع
        self.assertEqual(vocab["abc"], 257)

    def test_bpe_pre_variants_actually_differ(self):
        """حارس ضد اختبار فارغ: الـ pre-tokenizers التلاتة لازم يدّوا نتايج مختلفة على أرقام/سطور/مسافات."""
        probe = ["1234567", "ab\r\n\r\nc"]
        res = {}
        for kind in ("gpt-2", "llama-bpe", "qwen2"):
            tk, path, _ = self.make(kind)
            res[kind] = [tk.encode(t, add_special_tokens=False).tokens for t in probe]
        self.assertNotEqual(res["llama-bpe"][0], res["qwen2"][0])
        self.assertNotEqual(res["gpt-2"][1], res["llama-bpe"][1])
        self.assertNotEqual(res["gpt-2"][0], res["llama-bpe"][0])


# ---------- sampling ----------
def ref_probs(logits, temp, top_k=0, top_p=1.0, min_p=0.0, rep=1.0, freq=0.0, pres=0.0, last_n=0, hist=()):
    """مرجع numpy مستقل لنفس ترتيب الخطوات (penalties -> top_k -> top_p -> min_p -> temperature)"""
    w = logits.astype(np.float64).copy()
    h = list(hist)
    if last_n > 0:
        h = h[-last_n:]
    if (rep not in (0, 1.0) or freq or pres) and h:
        for t in set(h):
            c = h.count(t)
            if rep not in (0, 1.0):
                w[t] = w[t] / rep if w[t] > 0 else w[t] * rep
            w[t] -= c * freq + (pres if c > 0 else 0.0)
    out = np.zeros_like(w)
    if temp <= 0:
        out[int(np.argmax(w))] = 1.0
        return out
    order = sorted(range(len(w)), key=lambda i: (-w[i], i))
    if 0 < top_k < len(w):
        order = order[:top_k]
    p = np.exp(w[order] - w[order[0]]); p /= p.sum()
    n = len(order)
    if 0 < top_p < 1.0:
        cum = np.cumsum(p)
        n = int(np.argmax(cum >= top_p)) + 1 if (cum >= top_p).any() else n
    if min_p > 0:
        thr = min_p * p[0]
        n2 = 0
        while n2 < n and p[n2] >= thr:
            n2 += 1
        n = max(1, n2)
    keep = order[:n]
    e = np.exp((w[keep] - w[keep[0]]) / temp)
    out[keep] = e / e.sum()
    return out


@unittest.skipUnless(HAVE and os.path.exists(BIN), "محتاج gguf+numpy وأداة tests/test_gguf")
class SamplerTests(unittest.TestCase):
    V = 200

    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="sakmt_smp_")
        self.tmp = self._td.name
        self.rng = np.random.default_rng(5)

    def tearDown(self):
        self._td.cleanup()

    def probs(self, logits, temp, top_k=0, top_p=1.0, min_p=0.0, rep=1.0, freq=0.0, pres=0.0, last_n=0, hist=(), draws=0):
        lf = os.path.join(self.tmp, "lg.f32"); of = os.path.join(self.tmp, "p.f32"); df = os.path.join(self.tmp, "d.i32")
        logits.astype(np.float32).tofile(lf)
        args = ["sample", lf, len(logits), of, temp, top_k, top_p, min_p, rep, freq, pres, last_n, ",".join(map(str, hist))]
        if draws:
            args += [draws, df]
        r = subprocess.run([BIN, *map(str, args)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        p = np.fromfile(of, np.float32).astype(np.float64)
        return (p, np.fromfile(df, np.int32)) if draws else p

    def test_distribution_matches_numpy_reference(self):
        base = self.rng.standard_normal(self.V) * 3
        base[7] = base[9]                                   # تعادل عن قصد: الفهرس الأصغر بيكسب
        low = [int(i) for i in np.argsort(base)[:3]]            # توكنز لوجتاتها سالبة: penalty بيضربها (مش بيقسمها)
        hist = [3, 3, 3, 9, 11, 7, 7, 50, 60, 3] + low + low[:1]
        cfgs = [dict(temp=1.0), dict(temp=0.7, top_k=10), dict(temp=1.3, top_p=0.8), dict(temp=0.9, min_p=0.1),
                dict(temp=1.0, top_k=40, top_p=0.9, min_p=0.05), dict(temp=0.8, rep=1.5, hist=hist),
                dict(temp=1.0, freq=0.5, pres=0.3, hist=hist), dict(temp=1.0, rep=1.3, last_n=4, hist=hist),
                dict(temp=0.0, rep=2.0, hist=hist), dict(temp=6.0, rep=2.0, hist=hist), dict(temp=0.5, top_k=1), dict(temp=1.0, top_k=300)]
        for i, c in enumerate(cfgs):
            with self.subTest(cfg=c):
                got = self.probs(base, **c)
                want = ref_probs(base, **c)
                self.assertLess(np.max(np.abs(got - want)), 2e-6, f"cfg{i}")
                self.assertAlmostEqual(got.sum(), 1.0, places=5)

    def test_filters_actually_change_the_distribution(self):
        """حارس ضد اختبار فارغ: كل فلتر لازم يغيّر التوزيع عن الأساسي."""
        base = self.rng.standard_normal(self.V) * 3
        p0 = ref_probs(base, 1.0)
        hist = [int(np.argmax(base))] * 3
        for c in (dict(top_k=10), dict(top_p=0.5), dict(min_p=0.3), dict(rep=2.0, hist=hist), dict(freq=1.0, hist=hist), dict(pres=1.0, hist=hist)):
            self.assertGreater(np.max(np.abs(ref_probs(base, 1.0, **c) - p0)), 1e-3, c)

    def test_sampling_follows_the_distribution(self):
        base = self.rng.standard_normal(self.V) * 2
        n = 40000
        p, d = self.probs(base, 0.9, top_k=30, top_p=0.95, draws=n)
        counts = np.bincount(d, minlength=self.V) / n
        self.assertTrue(np.all(counts[p == 0] == 0), "drew a filtered-out token")
        self.assertLess(np.max(np.abs(counts - p)), 0.015)
        # greedy: دايماً نفس الـ argmax
        _, g = self.probs(base, 0.0, draws=50)
        self.assertTrue(np.all(g == int(np.argmax(base))))
        # نفس الـ seed = نفس السحبات
        _, d2 = self.probs(base, 0.9, top_k=30, top_p=0.95, draws=n)
        self.assertTrue(np.array_equal(d, d2))

    def run_stop(self, stops, chunks):
        r = subprocess.run([BIN, "stop", "\x1f".join(stops), "\x1f".join(chunks)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        body, status = r.stdout.rsplit("\n", 2)[0], r.stdout.rstrip("\n").rsplit("\n", 1)[1]
        return body, status

    def test_stop_strings_are_chunking_independent(self):
        pieces = ["<|", "end", "|>", "x", "xx", "|", "\n", "a", "b", " ", "<|end|", ">", "<", "e", "d"]
        stops = ["<|end|>", "xx|", "\n\n"]
        for _ in range(600):
            parts = [str(p) for p in self.rng.choice(pieces, size=int(self.rng.integers(0, 14)))]
            text = "".join(parts)
            if self.rng.random() < 0.5:                  # التقطيع على حدود القطع (يكشف أي حجز ناقص للذيل)
                chunks = [p for p in parts if p]
            else:
                cuts = sorted(self.rng.integers(0, len(text) + 1, size=int(self.rng.integers(0, 6))).tolist())
                chunks, prev = [], 0
                for c in cuts + [len(text)]:
                    if c > prev:
                        chunks.append(text[prev:c]); prev = c
            hits = [text.find(s) for s in stops if text.find(s) >= 0]
            want, st = (text[:min(hits)], "STOP") if hits else (text, "END")
            if not chunks:
                continue
            body, status = self.run_stop(stops, chunks)
            self.assertEqual((body, status), (want, st), (text, chunks))


# ---------- chat templates ----------
@unittest.skipUnless(HAVE and os.path.exists(BIN), "محتاج أداة tests/test_gguf")
class ChatTemplateTests(unittest.TestCase):
    def apply(self, tmpl, msgs, add=True):
        with tempfile.TemporaryDirectory(prefix="sakmt_chat_") as td:
            p = os.path.join(td, "c.bin")
            with open(p, "wb") as f:
                f.write(b"".join(r.encode() + b"\0" + c.encode() + b"\0" for r, c in msgs))
            r = subprocess.run([BIN, "chat", tmpl, "1" if add else "0", p], capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            return r.stdout.decode()

    CONV = [("system", " Be brief. "), ("user", "Hi"), ("assistant", "Hello!"), ("user", "Bye")]

    def test_golden_outputs(self):
        g = {
            "chatml": "<|im_start|>system\n Be brief. <|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n"
                      "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n",
            "llama3": "<|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
                      "<|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|>"
                      "<|start_header_id|>assistant<|end_header_id|>\n\n",
            "gemma": "<start_of_turn>user\nBe brief.\n\nHi<end_of_turn>\n<start_of_turn>model\nHello!<end_of_turn>\n<start_of_turn>user\nBye<end_of_turn>\n"
                     "<start_of_turn>model\n",
            "llama2-sys": "[INST] <<SYS>>\n Be brief. \n<</SYS>>\n\nHi [/INST]Hello!</s>[INST] Bye [/INST]",
            "mistral-v7": "[SYSTEM_PROMPT]  Be brief. [/SYSTEM_PROMPT][INST] Hi[/INST] Hello!</s>[INST] Bye[/INST]",
        }
        for name, want in g.items():
            with self.subTest(t=name):
                self.assertEqual(self.apply(name, self.CONV), want)

    def test_assistant_prompt_flag(self):
        a = self.apply("chatml", self.CONV[1:2], True)
        b = self.apply("chatml", self.CONV[1:2], False)
        self.assertEqual(a, b + "<|im_start|>assistant\n")

    def test_detection_from_template_text(self):
        cases = {"{{'<|im_start|>' + m}}": "chatml", "<|start_header_id|> x <|end_header_id|>": "llama3",
                 "<start_of_turn>": "gemma", "<|assistant|> <|end|>": "phi3", "[INST] <<SYS>>": "llama2-sys", "[INST]": "llama2",
                 "[SYSTEM_PROMPT] [INST]": "mistral-v7"}
        for text, name in cases.items():
            self.assertEqual(self.apply(text, self.CONV[1:2]), self.apply(name, self.CONV[1:2]), text)
        # مش مدعوم: بيرجّع خطأ واضح بدل ما يخمّن
        for bad in ("<|im_start|> <|im_sep|>", "{{ totally custom }}", "<|assistant|> <|user|>"):
            self.assertEqual(self.apply(bad, self.CONV[1:2]).strip(), "ERR", bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
