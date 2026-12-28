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
tools/sk_gen model.gguf --chat --system "رد باختصار"          # شات متعدد الأدوار من stdin (الـ template من الموديل)
tools/sk_gen model.gguf --chat --prompt "اهلا" --template chatml   # دور واحد
# sampling: --top-k --top-p --min-p --repeat-penalty --repeat-last-n --freq-penalty --presence-penalty
# --stop "نص" (يتكرر) | --kv q8 (KV cache مكمّم Q8_0: ذاكرة ~3.8x أقل) | --no-batch (prefill توكن توكن)
```

`--ram-mb` بيحدد ميزانية الرامات للأوزان (الباقي بيتقرا من الديسك عند الطلب وبيتخلّى بالـ LRU)، والمخرجات بتفضل متطابقة مهما كانت الميزانية. `--temp 0` (الافتراضي) greedy.

## السرعة

### سيرفر متوافق مع OpenAI
```
make -f sakmt.mk tools/sk_serve
tools/sk_serve model.gguf --port 8080 [--api-key KEY] [--ram-mb 512] [--ctx 4096] [--kv q8] [--template chatml]
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"مرحبا"}],"max_tokens":64,"stream":true}'
```
endpoints: `GET /health` و`GET /v1/models` و`POST /v1/chat/completions` و`POST /v1/completions` (stream بـ SSE وغير stream)، ومعاملات `temperature/top_p/top_k/min_p/seed/stop/max_tokens/frequency_penalty/presence_penalty/repeat_penalty`. بيسمع على `127.0.0.1` بس افتراضياً؛ لو فتحته على الشبكة (`--host 0.0.0.0`) استخدم `--api-key`. طلب واحد في الوقت (موديل واحد)، والـ KV cache بيتعاد استخدامه للطلبات اللي ليها نفس البداية. مفيش tool-calling ولا embeddings.

**الأمان:** السيرفر مصمم للاستخدام المحلي. الافتراضي: 127.0.0.1 فقط، ومفيش CORS (استخدم `--cors ORIGIN` لو صفحة ويب لازم تكلمه)، ويرفض `Host` غير loopback (ضد DNS rebinding) وأي POST من غير `Content-Type: application/json` (ضد CSRF من صفحات ويب)، ويرفض `Transfer-Encoding` و`Content-Length` المكرر، ومهلة كلية 20 ثانية لقراءة الطلب (ضد slowloris)، ومقارنة الـ API key بزمن ثابت، والمفتاح ممكن من `SAKMT_API_KEY` بدل `--api-key` (اللي بيظهر في `ps`). **حدود معروفة:** السيرفر بيخدّم طلب واحد في المرة (single-thread) فمش مناسب للتعرّض المباشر للإنترنت من غير reverse proxy بيحدّ المعدل، وما فيهوش TLS. القراءة من ملفات GGUF متفحصة بـ fuzzing (5000 ملف متعدّل + 500 tokenizer + 2400 طلب HTTP تحت ASan/UBSan من غير crash)، لكن افتح موديلات من مصادر موثوقة برضه.

### MoE في GGUF
معماريات **mixtral** (llama مع خبراء) و**qwen2moe** (مع shared expert وبوابة sigmoid) و**qwen3moe**، بتوجيه مطابق لـ llama.cpp (softmax على كل الخبراء ثم top-k ثم renormalize حسب المعمارية). الـ tensors المكدّسة (`ffn_*_exps`) بتتقسم عند الفتح لخبير = entry مستقل، فكل خبير بيتحمّل ويتخلّى لوحده تحت ميزانية الرامات (والـ mmap بيلمس صفحات الخبراء المختارة بس). بترفض بوضوح: المعماريات التانية. **deepseek2** (V2/V3/R1 بصيغة MLA الحديثة، أي الملفات اللي فيها `attention.key_length_mla`): latent attention بصيغة الـ absorbed (الـ KV cache لكل توكن = `kv_lora + rope` بس، مشترك بين الـ heads)، مع q-lora اختياري، وأول N طبقات dense ثم MoE بـ softmax أو sigmoid، و`exp_probs_b` bias، وgrouped routing، وshared experts، وYaRN بحسابات mscale بتاعة deepseek؛ متحقق مقابل llama.cpp وHF transformers (عن طريق محوّل llama.cpp الحقيقي على موديلات HF صغيرة، تطابق ~1e-7). الملفات القديمة اللي فيها `attn_kv_b` المدموج (من غير `key_length_mla`) بتشتغل كمان بمسار منفصل بيخزّن K/V كاملين لكل head (cache أكبر)؛ KV Q8 مع MLA بيترفض. الـ prefill في MoE توكن توكن (التوجيه لكل توكن لوحده).

### GPU عبر OpenCL (و accelerators)
`backends/opencl.c` بيشغّل الـ matmul على الجهاز لكل صيغ GGUF المدعومة (F32/F16/BF16 وQ4_0…Q6_K)، والأوزان بتتنسخ لـ buffers على الجهاز بميزانية VRAM (LRU؛ `--vram-mb N`) وبتتحرر لما الـ store يطردها من الرامات. libOpenCL بتتحمّل وقت التشغيل (`dlopen`) فمفيش dependency وقت البناء؛ لو مفيش مكتبة/جهاز النواة بتكمّل على الـ CPU. الاختيار: GPU ثم ACCELERATOR (بعض الـ NPUs بتظهر كده)؛ أجهزة الـ CPU (زي pocl) بتتتجاهل إلا بـ `SAKMT_CL_ALLOW_CPU=1`. `SAKMT_BACKEND=opencl|cpu-ref` بيجبر اختيار، و`SAKMT_CL_DEVICE=N` بيحدد الجهاز. **تحذير صريح:** اتختبر على pocl (OpenCL على CPU) بس، مفيش GPU حقيقي هنا؛ الـ kernel بسيط (work-item لكل صف) والأولوية للصحة مش للسرعة، فالأداء على GPU حقيقي مش متقاس. مفيش CUDA/Vulkan/Metal ولا SDK خاص بأي NPU (Intel/Qualcomm/Apple).

### GPU عبر Vulkan (NVIDIA / AMD / Intel / Apple عبر MoltenVK / موبايل)
`backends/vulkan.c` بيعمل نفس شغل الـ OpenCL بـ compute shader واحد (`backends/vk_mm.comp`، ومترجم SPIR-V جاهز في `backends/vk_spv.h`؛ `tools/gen_vk_spv.sh` بيعيد توليده لو عدّلت الـ shader وعندك glslangValidator). نفس الصيغ (F32/F16/BF16 وQ4_0…Q6_K)، والأوزان بتترفع لـ buffers device-local عن طريق staging بميزانية VRAM (LRU). libvulkan بتتحمّل وقت التشغيل (`dlopen`) فمفيش dependency وقت البناء، ولو مفيش مكتبة/جهاز النواة بتكمّل على backend تاني. الاختيار: discrete ثم integrated ثم virtual؛ أجهزة الـ CPU (lavapipe) بتتتجاهل إلا بـ `SAKMT_VK_ALLOW_CPU=1`؛ `SAKMT_BACKEND=vulkan` بيجبره، و`SAKMT_VK_DEVICE=N` و`SAKMT_VK_BUDGET=بايت`. **تحذير صريح:** اتختبر على lavapipe (Vulkan على CPU) ومعاه validation layer من غير أخطاء، ومفيش GPU حقيقي هنا؛ الـ shader بسيط (invocation لكل صف) فأداؤه على كارت حقيقي لسه ما اتقاسش.

الـ matmul على الـ CPU بيختار نواة AVX2/FMA (x86) أو NEON (aarch64) وقت التشغيل (من غير flags وقت البناء) وبيوزّع الصفوف على threads (`--threads N` أو `SAKMT_THREADS`؛ الافتراضي عدد الأنوية). النتيجة متطابقة بايت ببايت مهما كان عدد الـ threads. `make -f sakmt.mk tools/sk_bench && tools/sk_bench 4096 4096` بيقيس كل صيغة.

قياس على جهاز التطوير (VM بنواتين، x86 مع AVX2، مصفوفة 4096x4096، matvec واحد، thread واحد): قبل التحسين كانت Q4_0 حوالي 18.5 ms وQ6_K حوالي 28 ms؛ بعده Q4_0 حوالي 1.8 ms وQ4_K حوالي 2.5 ms وQ6_K حوالي 3.2 ms وQ5_K حوالي 2.5 ms، وبـ threadين أسرع بحوالي 1.5 ضعف. دي أرقام جهاز واحد وmatvec على أوزان عشوائية، مش سرعة توليد موديل حقيقي. على aarch64 فيه نواة NEON بنفس المنطق (فك مدموج لكل الصيغ)، اتحقق من صحتها بنفس الاختبارات تحت qemu؛ **ما اتقاسش أداء ARM حقيقي** (qemu مش مقياس سرعة).

## الاختبارات

```bash
make            # اختبارات النواة + الواجهة
make sk-asan    # نفس اختبارات النواة تحت ASan/UBSan
pip install gguf numpy sentencepiece tokenizers   # اختبارات GGUF والـ tokenizer بتتخطى نفسها لو دول مش موجودين
tools/fetch-upstream-tests.sh   # اختبارات kimi-k3-in-c الأصلية (تحمّل الـ fixtures مؤقتاً)
```

## حدود معروفة

- النواة الخاصة بنا (`core/`) بتقرأ safetensors (F32/F16/BF16) وGGUF v2/v3. في GGUF الأوزان بتفضل **مكمّمة في الرامات** وبتتفك صف بصف وقت الحساب (Q4_0 وQ4_1 وQ5_0 وQ5_1 وQ8_0 وQ4_K وQ5_K وQ6_K وF16 وBF16)، وميزانية الرامات بتتحسب بالحجم الفعلي.
- تشغيل GGUF في النواة: معماريات **llama (وmistral/llama3)** و**qwen2** و**qwen3** و**gemma** و**gemma2** (post-norms وsoft-capping للـ attention والـ logits وsliding-window على الطبقات الزوجية) و**phi3** (qkv وffn مدموجين بيتقسموا من غير نسخ + **LongRoPE**: `rope_factors_long/short` بنفس قاعدة llama.cpp، long لو الـ context أكبر من `original_context_length`) و**gemma3** (q/k-norm وpost-norms وsliding-window بنمط 5 محلي : 1 global، وrope base منفصل للطبقات المحلية بدون scaling، وfinal softcap اختياري؛ متحقق مقابل llama.cpp) و**mixtral/qwen2moe/qwen3moe** (MoE)، مع rope بنمطيه (عادي/NEOX)، وbiases الـ q/k/v، وq/k-norm (qwen3)، وGELU وembedding*sqrt(d) (gemma)، وrope scaling (linear وYaRN و`rope_freqs.weight` زي llama3.1). بترفض بسبب واضح: partial rotary (llama.cpp نفسه بيرفضه للمعماريات دي)، biases الـ FFN/output، وأنواع التكميم الأخرى (Q2_K وQ3_K وIQ*). الـ tokenizer: SentencePiece بصيغة llama (مع byte fallback)، وbyte-level BPE (`gpt2`) بـ pre-tokenizers: gpt-2 وllama-bpe (llama3) وqwen2 وdeepseek-v3 وdeepseek-llm وdeepseek-coder (regex بالتتابع، متحقق مقابل HF tokenizers وllama.cpp نفسه؛ الاستثناء الوحيد: مسافة قبل U+3000 في deepseek-llm، فيها نتبع llama.cpp مش HF)؛ pre-tokenizers تانية (falcon وغيرها) بترفض بوضوح. جداول Unicode (\p{L} و\p{N} و\p{P} و\p{S} و\p{M}) متولّدة من Unicode 15.1 (unicodedata بتاع بايثون) (`tools/gen_unicode.py`). الأوزان بتتقري بـ **mmap** (بدون نسخ، والإخلاء بـ `madvise(DONTNEED)` فالرامات الفعلية بتفضل في حدود الميزانية؛ `SAKMT_NO_MMAP=1` يرجّع القراءة العادية). الـ **prefill بيتعمل بدفعات** (32 توكن مع بعض: كل وزن بيتقري مرة واحدة للدفعة، والنتيجة مطابقة بايت ببايت للتوكن توكن). الـ **sampling** كامل: repeat/frequency/presence penalties ثم top-k وtop-p وmin-p وtemperature بـ seed ثابت، مع **stop strings** بتشتغل مع الـ streaming. **Chat templates** من غير Jinja: chatml وllama2 وllama3 وgemma وphi3 وzephyr وmistral (v1/v3/v3-tekken/v7) بتتعرف من `tokenizer.chat_template`؛ templates تانية بترفض بوضوح (استخدم `--template NAME`). **KV cache Q8_0** اختياري (`--kv q8`، لازم head_dim من مضاعفات 32) بفرق دقة صغير. الشات بيعيد استخدام الـ KV بين الأدوار (بيحسب بس الجزء الجديد).
- فيه نواة AVX2 على x86 ونواة NEON على aarch64 (انظر «السرعة»)؛ أي معالج تاني بيستخدم المسار السكالر الأبطأ. ما اتقارنش بسرعة llama.cpp ولا اتقاس موديل حقيقي.
- النواة بتفترض little-endian (x86 وARM).
- الـ tokenizers اتقارنت على vocabs حقيقية (llama-spm وgpt-2 وllama-bpe وqwen2) بالنتايج الرسمية من llama.cpp (47 نص لكل vocab) + 12,000 نص عشوائي (unicode ومسافات وأسطر وspecial tokens) ضد libllama نفسها: صفر اختلاف. الموديلات الجديدة (qwen2/qwen3/gemma وlinear/YaRN/rope_freqs) اتقارنت logits-بـ-logits مع llama.cpp على أوزان F32 مولّدة وقت الاختبار: فرق نسبي ~4e-4 (نفس ضوضاء llama العادي، وتطابق argmax). الملفات المرجعية مش مشمولة في المشروع. ما اتجرّب موديل بأوزان حقيقية لأن بيئة التطوير ما بتوصلش لـ Hugging Face.
- ما فيهاش MXFP4 ولا KDA/MLA؛ دي تأتي من `engines/`.
- طبقة الـ VRAM في النواة الخاصة محاكاة محاسبية على CPU. الـ GPU الحقيقي يأتي من `colibri` (CUDA/Vulkan) ولم يُختبر في بيئة التطوير لعدم وجود كرت.
- الـ NPU يُكتشف ويُبلَّغ عنه فقط، ولا يُفعَّل تلقائياً.
- أرقام تقسيم الميزانية لـ Kimi K3 (`trunk` و`cache`) تقديرية ولم تُقس على الموديل الكامل.
- لم تُشغَّل أي نماذج حقيقية؛ فقط الاختبارات الخالية من الأوزان.

## الرخصة

الكود الأصلي (`core/` و`backends/` و`tests/` و`tools/` وملفات البناء): **GPL-3.0-only**، حقوق النشر لـ Mostafa Ashraf Mostafa Eldoushy (مصطفى اشرف مصطفي الدعوشي) وKmtAa. النص في `LICENSE`.

المحركان داخل `engines/` يبقيان **Apache-2.0** بحقوق مؤلفيهما ولم يُعدَّل أي ملف فيهما، والمشروع المدمج يُوزَّع بشروط GPL-3.0 (Apache-2.0 متوافقة مع GPL-3.0 في هذا الاتجاه). التفاصيل في `NOTICE` و`UPSTREAM.lock`.

الأوزان غير مشمولة ولها رخصها الخاصة.
