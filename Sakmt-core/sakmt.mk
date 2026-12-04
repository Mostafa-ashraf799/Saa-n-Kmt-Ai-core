# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
# تشغيل:  make -f sakmt.mk sk-test     (على macOS استخدم gmake)
.RECIPEPREFIX := >
CC        ?= cc
SK_SRC     = core/quant.c core/gguf.c core/tokenizer.c core/backend.c core/store.c core/model.c backends/cpu_ref.c
SK_HDR     = core/sakmt.h core/backend.h core/store.h core/model.h core/quant.h core/gguf.h core/tokenizer.h
SK_CFLAGS  = -O2 -g -std=gnu99 -Wall -Wextra -Wpedantic -pthread

.PHONY: sk-test sk-test-avx2 sk-asan sk-clean sk-test-gguf

tests/test_backend: tests/test_backend.c $(SK_SRC) $(SK_HDR)
> $(CC) $(SK_CFLAGS) -o $@ tests/test_backend.c $(SK_SRC) -lm

tests/test_model: tests/test_model.c $(SK_SRC) $(SK_HDR)
> $(CC) $(SK_CFLAGS) -o $@ tests/test_model.c $(SK_SRC) -lm

tools/sk_bench: tools/sk_bench.c $(SK_SRC) $(SK_HDR)
> $(CC) $(SK_CFLAGS) -o $@ tools/sk_bench.c $(SK_SRC) -lm

tools/sk_gen: tools/sk_gen.c $(SK_SRC) $(SK_HDR)
> $(CC) $(SK_CFLAGS) -o $@ tools/sk_gen.c $(SK_SRC) -lm

tests/test_gguf: tests/test_gguf.c $(SK_SRC) $(SK_HDR)
> $(CC) $(SK_CFLAGS) -o $@ tests/test_gguf.c $(SK_SRC) -lm

# بيتخطى لو gguf/numpy مش متسطّبين (pip install gguf numpy)
sk-test-gguf: tests/test_gguf tools/sk_gen
> python3 tests/test_gguf.py

sk-test: tests/test_backend tests/test_model sk-test-gguf
> ./tests/test_backend
> ./tests/test_model

sk-test-avx2: tests/test_backend.c tests/test_model.c $(SK_SRC) $(SK_HDR)
> $(CC) $(SK_CFLAGS) -mavx2 -mfma -o tests/test_backend_avx2 tests/test_backend.c $(SK_SRC) -lm
> $(CC) $(SK_CFLAGS) -mavx2 -mfma -o tests/test_model_avx2 tests/test_model.c $(SK_SRC) -lm
> $(CC) $(SK_CFLAGS) -mavx2 -mfma -o tests/test_gguf_avx2 tests/test_gguf.c $(SK_SRC) -lm
> ./tests/test_backend_avx2
> ./tests/test_model_avx2
> SAKMT_TEST_GGUF=tests/test_gguf_avx2 python3 tests/test_gguf.py

sk-asan: tests/test_backend.c tests/test_model.c $(SK_SRC) $(SK_HDR)
> $(CC) -O1 -g -std=gnu99 -fsanitize=address,undefined -fno-omit-frame-pointer -pthread -o tests/test_backend_asan tests/test_backend.c $(SK_SRC) -lm
> $(CC) -O1 -g -std=gnu99 -fsanitize=address,undefined -fno-omit-frame-pointer -pthread -o tests/test_model_asan tests/test_model.c $(SK_SRC) -lm
> $(CC) -O1 -g -std=gnu99 -fsanitize=address,undefined -fno-omit-frame-pointer -pthread -o tests/test_gguf_asan tests/test_gguf.c $(SK_SRC) -lm
> $(CC) -O1 -g -std=gnu99 -fsanitize=address,undefined -fno-omit-frame-pointer -pthread -o tools/sk_gen_asan tools/sk_gen.c $(SK_SRC) -lm
> ./tests/test_backend_asan
> ./tests/test_model_asan
> SAKMT_TEST_GGUF=tests/test_gguf_asan SAKMT_TEST_GEN=tools/sk_gen_asan python3 tests/test_gguf.py

sk-clean:
> rm -f tests/test_backend tests/test_model tests/test_gguf tools/sk_gen tools/sk_bench tools/sk_gen_* tests/test_*_avx2 tests/test_*_asan
