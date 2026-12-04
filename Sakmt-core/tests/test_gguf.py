# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
"""اختبار GGUF مقابل مكتبة gguf-py ومرجع numpy مستقل.
كل البيانات عشوائية وبتتولد في مجلد مؤقت وبتتمسح. بيتخطى لو gguf/numpy مش موجودين."""
import os, subprocess, tempfile, unittest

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


# نوع كل مصفوفة في كل طبقة: بيغطي كل الصيغ مع بعض
LAYER_TYPES = [
    dict(attn_q="Q4_K", attn_k="Q5_K", attn_v="Q6_K", attn_output="Q8_0", ffn_gate="Q4_0", ffn_up="Q5_0", ffn_down="Q4_1"),
    dict(attn_q="Q8_0", attn_k="Q4_1", attn_v="Q5_1", attn_output="Q6_K", ffn_gate="Q5_K", ffn_up="Q4_K", ffn_down="F16"),
    dict(attn_q="F16", attn_k="Q5_0", attn_v="Q4_0", attn_output="Q4_K", ffn_gate="BF16", ffn_up="Q6_K", ffn_down="Q5_K"),
]


def write_model(path, rng, tied=False, arch="llama", extra=None, drop=None, vocab=None):
    T = Tiny
    V = vocab or T.vocab
    w = gguf.GGUFWriter(path, arch)
    w.add_context_length(T.ctx); w.add_embedding_length(T.dim); w.add_block_count(T.layers)
    w.add_feed_forward_length(T.ffn); w.add_head_count(T.heads); w.add_head_count_kv(T.kv)
    w.add_layer_norm_rms_eps(T.eps); w.add_rope_freq_base(T.theta)
    for fn in (extra or []):
        fn(w)
    ref = {}

    def put(name, qt, rows, cols):
        if drop == name:
            return
        arr, rdt, r = weight(qt, rows, cols, rng)
        w.add_tensor(name, arr, raw_dtype=rdt) if rdt is not None else w.add_tensor(name, arr)
        ref[name] = r

    def put_norm(name, dt):
        v = (1.0 + 0.1 * rng.standard_normal(T.dim)).astype(np.float32)
        if dt == "F16":
            arr = v.astype(np.float16); ref[name] = arr.astype(np.float64); w.add_tensor(name, arr)
        elif dt == "BF16":
            raw = quants.quantize(v, Q.BF16); ref[name] = quants.dequantize(raw, Q.BF16).astype(np.float64)
            w.add_tensor(name, raw, raw_dtype=Q.BF16)
        else:
            ref[name] = v.astype(np.float64); w.add_tensor(name, v)

    qd, kvd = T.heads * T.hd, T.kv * T.hd
    put("token_embd.weight", "Q6_K" if not tied else "Q8_0", V, T.dim)
    for l in range(T.layers):
        ty = LAYER_TYPES[l]
        put_norm(f"blk.{l}.attn_norm.weight", "F32" if l != 1 else "F16")
        put(f"blk.{l}.attn_q.weight", ty["attn_q"], qd, T.dim)
        put(f"blk.{l}.attn_k.weight", ty["attn_k"], kvd, T.dim)
        put(f"blk.{l}.attn_v.weight", ty["attn_v"], kvd, T.dim)
        put(f"blk.{l}.attn_output.weight", ty["attn_output"], T.dim, qd)
        put_norm(f"blk.{l}.ffn_norm.weight", "F32")
        put(f"blk.{l}.ffn_gate.weight", ty["ffn_gate"], T.ffn, T.dim)
        put(f"blk.{l}.ffn_up.weight", ty["ffn_up"], T.ffn, T.dim)
        put(f"blk.{l}.ffn_down.weight", ty["ffn_down"], T.dim, T.ffn)
    put_norm("output_norm.weight", "BF16")
    if not tied:
        put("output.weight", "Q6_K", V, T.dim)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return ref


def ref_forward(ref, tokens, tied):
    """مرجع float64 مستقل: llama dense، RoPE بالأزواج المتجاورة، GQA، SwiGLU."""
    T = Tiny
    rms = lambda x, g: x / np.sqrt(np.mean(x * x) + T.eps) * g
    rep = T.heads // T.kv
    K = [[] for _ in range(T.layers)]; V = [[] for _ in range(T.layers)]
    out = []

    def rope(v, nh, pos):
        v = v.reshape(nh, T.hd).copy()
        for i in range(T.hd // 2):
            ang = pos * T.theta ** (-2.0 * i / T.hd)
            c, s_ = np.cos(ang), np.sin(ang)
            a, b = v[:, 2 * i].copy(), v[:, 2 * i + 1].copy()
            v[:, 2 * i] = a * c - b * s_
            v[:, 2 * i + 1] = a * s_ + b * c
        return v

    for pos, tok in enumerate(tokens):
        x = ref["token_embd.weight"][tok].copy()
        for l in range(T.layers):
            g = lambda n: ref[f"blk.{l}.{n}.weight"]
            xn = rms(x, g("attn_norm"))
            q = rope(g("attn_q") @ xn, T.heads, pos)
            k = rope(g("attn_k") @ xn, T.kv, pos)
            v = (g("attn_v") @ xn).reshape(T.kv, T.hd)
            K[l].append(k); V[l].append(v)
            att = np.zeros((T.heads, T.hd))
            for h in range(T.heads):
                sc = np.array([q[h] @ K[l][p][h // rep] for p in range(pos + 1)]) / np.sqrt(T.hd)
                e = np.exp(sc - sc.max()); e /= e.sum()
                att[h] = sum(e[p] * V[l][p][h // rep] for p in range(pos + 1))
            x = x + g("attn_output") @ att.reshape(-1)
            xn = rms(x, g("ffn_norm"))
            gt, up = g("ffn_gate") @ xn, g("ffn_up") @ xn
            x = x + g("ffn_down") @ (gt / (1 + np.exp(-gt)) * up)
        xn = rms(x, ref["output_norm.weight"])
        head = ref["token_embd.weight"] if tied else ref["output.weight"]
        out.append(head @ xn)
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
        peak = int(out.split("peak_ram=")[1])
        f32 = 4 * (Tiny.vocab * Tiny.dim * 2 + Tiny.layers * (2 * Tiny.heads * Tiny.hd * Tiny.dim + 2 * Tiny.kv * Tiny.hd * Tiny.dim
                                                             + 3 * Tiny.ffn * Tiny.dim))
        self.assertLess(peak, 0.5 * f32, f"peak {peak} vs f32 {f32}")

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
            "arch": (dict(arch="qwen2"), "architecture"),
            "moe": (dict(extra=[lambda w: w.add_uint32("llama.expert_count", 4)]), "MoE"),
            "rope": (dict(extra=[lambda w: w.add_string("llama.rope.scaling.type", "linear")]), "rope scaling"),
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

    def test_unsupported_tokenizer_rejected(self):
        p = os.path.join(self.tmp, "bpe.gguf")
        w = gguf.GGUFWriter(p, "llama"); w.add_tokenizer_model("gpt2"); w.add_token_list(["a", "b"])
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        rc, _, err = run_out("tokenize", p, p)
        self.assertEqual(rc, 4)
        self.assertIn("not supported", err)


if __name__ == "__main__":
    unittest.main(verbosity=2)
