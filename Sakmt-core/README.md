<!-- SPDX-License-Identifier: GPL-3.0-only -->
<!-- Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa -->
# Sakmt core

نواة لتشغيل نماذج الذكاء الاصطناعي على أي هاردوير، بنسخة واحدة تختار الطريقة المناسبة وقت التشغيل:

| النسخة | الهدف | الميزانية |
|---|---|---|
| `cpu` | معالجات x86؛ تستخدم الـ iGPU لو موجود | `--ram-gb` أي رقم |
| `gpu` | كروت الشاشة؛ الـ VRAM هي الطبقة الأولى والرامات طبقة ثانية | `--vram-gb` و`--ram-gb` |
| `arm` | معالجات aarch64 | `--ram-gb` |

```
core/      النواة الخاصة بنا: backend API، مخزن tensors بثلاث طبقات (ديسك/رامات/VRAM)، planner، forward dense/MoE، قارئ GGUF، فك التكميم (quant)
backends/  backend مرجعي للـ CPU (AVX2 اختياري)
engines/   المحركان المدمجان كما هما: kimi-k3-in-c (C خالص، CPU) و colibri (C + CUDA/Vulkan/Metal، عائلات كثيرة)
tools/     sakmt (الواجهة الموحدة)، fetch-upstream-tests.sh
tests/     اختبارات النواة والواجهة (النماذج الوهمية تتولد مؤقتاً وتُمسح)
```

## الاستخدام

```bash
python3 tools/sakmt doctor                       # يكتشف الهاردوير ويقترح النسخة
python3 tools/sakmt build --engine all           # يبني المحركين
python3 tools/sakmt plan  ~/model --ram-gb 12    # يطبع الأمر من غير تنفيذ
python3 tools/sakmt run   ~/model --ram-gb 12 --prompt "..."
```

التوجيه حسب `model_type` في `config.json`:
- عائلة Kimi K3: محرك `kimi-k3-in-c` على CPU/ARM، و`colibri` عند وجود GPU.
- أي عائلة أخرى (MoE أو dense مثل Qwen3.x وGLM وDeepSeek): تُسلَّم إلى `colibri`، وهو من يتحقق من العائلة.

## توليد نص من ملف GGUF (النواة الخاصة بنا)

```bash
make -f sakmt.mk tools/sk_gen
tools/sk_gen model.gguf --prompt "مرحبا" -n 64 --ram-mb 512 --ctx 2048 [--temp 0.8 --seed 7]
```

`--ram-mb` بيحدد ميزانية الرامات للأوزان (الباقي بيتقرا من الديسك عند الطلب وبيتخلّى بالـ LRU)، والمخرجات بتفضل متطابقة مهما كانت الميزانية. `--temp 0` (الافتراضي) greedy.

## السرعة

الـ matmul على الـ CPU بيختار نواة AVX2/FMA (x86) أو NEON (aarch64) وقت التشغيل (من غير flags وقت البناء) وبيوزّع الصفوف على threads (`--threads N` أو `SAKMT_THREADS`؛ الافتراضي عدد الأنوية). النتيجة متطابقة بايت ببايت مهما كان عدد الـ threads. `make -f sakmt.mk tools/sk_bench && tools/sk_bench 4096 4096` بيقيس كل صيغة.

قياس على جهاز التطوير (VM بنواتين، x86 مع AVX2، مصفوفة 4096x4096، matvec واحد، thread واحد): قبل التحسين كانت Q4_0 حوالي 18.5 ms وQ6_K حوالي 28 ms؛ بعده Q4_0 حوالي 1.8 ms وQ4_K حوالي 2.5 ms وQ6_K حوالي 3.2 ms وQ5_K حوالي 2.5 ms، وبـ threadين أسرع بحوالي 1.5 ضعف. دي أرقام جهاز واحد وmatvec على أوزان عشوائية، مش سرعة توليد موديل حقيقي. على aarch64 فيه نواة NEON بنفس المنطق (فك مدموج لكل الصيغ)، اتحقق من صحتها بنفس الاختبارات تحت qemu؛ **ما اتقاسش أداء ARM حقيقي** (qemu مش مقياس سرعة).

## الاختبارات

```bash
make            # اختبارات النواة + الواجهة
make sk-asan    # نفس اختبارات النواة تحت ASan/UBSan
pip install gguf numpy sentencepiece   # اختبارات GGUF والـ tokenizer بتتخطى نفسها لو دول مش موجودين
tools/fetch-upstream-tests.sh   # اختبارات kimi-k3-in-c الأصلية (تحمّل الـ fixtures مؤقتاً)
```

## حدود معروفة

- النواة الخاصة بنا (`core/`) بتقرأ safetensors (F32/F16/BF16) وGGUF v2/v3. في GGUF الأوزان بتفضل **مكمّمة في الرامات** وبتتفك صف بصف وقت الحساب (Q4_0 وQ4_1 وQ5_0 وQ5_1 وQ8_0 وQ4_K وQ5_K وQ6_K وF16 وBF16)، وميزانية الرامات بتتحسب بالحجم الفعلي.
- تشغيل GGUF في النواة: **llama dense فقط** (GQA + RoPE عادي + SwiGLU). بترفض بسبب واضح: MoE، rope scaling (`rope_freqs`)، الـ biases، أي arch غير llama (مثل qwen وgemma)، وأنواع التكميم الأخرى (Q2_K وQ3_K وIQ*). الـ tokenizer المدعوم هو SentencePiece بصيغة llama (`tokenizer.ggml.model = llama`) مع byte fallback؛ موديلات BPE/GPT2 (Qwen وغيرها) بتتسلّم لـ `engines/`. الـ sampling: greedy أو temperature فقط (بدون top-p/top-k أو repetition penalty). مفيش chat template.
- فيه نواة AVX2 على x86 ونواة NEON على aarch64 (انظر «السرعة»)؛ أي معالج تاني بيستخدم المسار السكالر الأبطأ. ما اتقارنش بسرعة llama.cpp ولا اتقاس موديل حقيقي.
- النواة بتفترض little-endian (x86 وARM).
- ما فيهاش MXFP4 ولا KDA/MLA؛ دي تأتي من `engines/`.
- طبقة الـ VRAM في النواة الخاصة محاكاة محاسبية على CPU. الـ GPU الحقيقي يأتي من `colibri` (CUDA/Vulkan) ولم يُختبر في بيئة التطوير لعدم وجود كرت.
- الـ NPU يُكتشف ويُبلَّغ عنه فقط، ولا يُفعَّل تلقائياً.
- أرقام تقسيم الميزانية لـ Kimi K3 (`trunk` و`cache`) تقديرية ولم تُقس على الموديل الكامل.
- لم تُشغَّل أي نماذج حقيقية؛ فقط الاختبارات الخالية من الأوزان.

## الرخصة

الكود الأصلي (`core/` و`backends/` و`tests/` و`tools/` وملفات البناء): **GPL-3.0-only**، حقوق النشر لـ Mostafa Ashraf Mostafa Eldoushy (مصطفى اشرف مصطفي الدعوشي) وKmtAa. النص في `LICENSE`.

المحركان داخل `engines/` يبقيان **Apache-2.0** بحقوق مؤلفيهما ولم يُعدَّل أي ملف فيهما، والمشروع المدمج يُوزَّع بشروط GPL-3.0 (Apache-2.0 متوافقة مع GPL-3.0 في هذا الاتجاه). التفاصيل في `NOTICE` و`UPSTREAM.lock`.

الأوزان غير مشمولة ولها رخصها الخاصة.
