#!/bin/sh
# بيولّد backends/vk_spv.h من backends/vk_mm.comp (محتاج glslangValidator و python3)
set -e
cd "$(dirname "$0")/.."
T=$(mktemp -d)
glslangValidator -V --target-env vulkan1.0 backends/vk_mm.comp -o "$T/mm.spv" >/dev/null
python3 - "$T/mm.spv" > backends/vk_spv.h <<'PY'
import struct, sys
d = open(sys.argv[1], "rb").read()
w = struct.unpack("<%dI" % (len(d) // 4), d)
print("/* مولَّد من backends/vk_mm.comp بـ tools/gen_vk_spv.sh — ماتعدّلوش بإيدك */")
print("static const uint32_t SK_VK_SPV[] = {")
for i in range(0, len(w), 8): print("  " + ", ".join("0x%08x" % x for x in w[i:i+8]) + ",")
print("};")
PY
rm -rf "$T"
