# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
include sakmt.mk
.DEFAULT_GOAL := test-all
.PHONY: test-launcher engines test-all doctor

test-launcher:
> python3 tests/test_launcher.py

engines:
> python3 tools/sakmt build --engine all

doctor:
> python3 tools/sakmt doctor

test-all: sk-test test-launcher
