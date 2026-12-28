#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
"""بيولّد core/unicode_tab.h: مدى الحروف (\\p{L}) والأرقام (\\p{N}) والترقيم (\\p{P}) والرموز (\\p{S}) والعلامات (\\p{M}) من unicodedata بتاع بايثون.
الملف المتولّد متحط في المشروع؛ السكريبت ده للصيانة بس (python3 tools/gen_unicode.py > core/unicode_tab.h)."""
import sys, unicodedata

def ranges(pred):
    out, start, prev = [], None, None
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            ok = False
        else:
            ok = pred(chr(cp))
        if ok:
            if start is None: start = cp
            prev = cp
        elif start is not None:
            out.append((start, prev)); start = None
    if start is not None: out.append((start, prev))
    return out

def emit(name, rs):
    print(f"static const uint32_t {name}[][2] = {{")
    line = "   "
    for a, b in rs:
        item = f" {{0x{a:X},0x{b:X}}},"
        if len(line) + len(item) > 100: print(line); line = "   "
        line += item
    print(line); print("};")
    print(f"#define {name.upper()}_N {len(rs)}")

print("/* SPDX-License-Identifier: GPL-3.0-only */")
print("/* مولَّد بـ tools/gen_unicode.py (Unicode %s). متعدّلش بإيدك. */" % unicodedata.unidata_version)
print("#ifndef SAKMT_UNICODE_TAB_H\n#define SAKMT_UNICODE_TAB_H\n#include <stdint.h>")
emit("sk_uni_letter", ranges(lambda c: unicodedata.category(c)[0] == "L"))
emit("sk_uni_number", ranges(lambda c: unicodedata.category(c)[0] == "N"))
emit("sk_uni_punct", ranges(lambda c: unicodedata.category(c)[0] == "P"))
emit("sk_uni_symbol", ranges(lambda c: unicodedata.category(c)[0] == "S"))
emit("sk_uni_mark", ranges(lambda c: unicodedata.category(c)[0] == "M"))
print("#endif")
