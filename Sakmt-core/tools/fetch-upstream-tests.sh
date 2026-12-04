#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
#
# الـ fixtures (موديلات صغيرة وهمية) بتاعة المشروع الأصلي مش بتتشحن مع sakmt.
# السكريبت ده بيجيبها من الـ commit المثبت في UPSTREAM.lock في مجلد مؤقت ويشغّل اختبارات kimi-k3-in-c الأصلية.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SHA="$(awk '$1=="kimi-k3-in-c"{print $3}' "$HERE/UPSTREAM.lock")"
[ -n "$SHA" ] || { echo "UPSTREAM.lock: kimi-k3-in-c entry not found" >&2; exit 1; }
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
git clone --quiet https://github.com/FareedKhan-dev/kimi-k3-in-c.git "$TMP/k3"
git -C "$TMP/k3" checkout --quiet "$SHA"
make -C "$TMP/k3" -j"$(nproc)" test
