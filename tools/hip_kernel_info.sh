#!/usr/bin/env bash
# What AMD's compiler made of each of our GPU kernels: argument bytes, scratch memory, registers, wave
# size. (rocPRIM's own kernels, used for the scan and the reductions, are left out.)
# Works without a GPU.
#   Usage: tools/hip_kernel_info.sh <object file or executable built with QSIM_ENABLE_HIP> [arch]
# Fails if the file has no code for that architecture (default gfx942 = MI300X).
#
# Scratch above 0 means the kernel keeps something in slow per-thread memory, for example a copy of a
# matrix that was passed as a kernel argument. Spills are scalar registers that didn't fit (the limit is
# about 100) and moved to vector registers.
set -euo pipefail

file=$1
arch=${2:-gfx942}
llvm=${ROCM_PATH:-/opt/rocm}/lib/llvm/bin
demangle=$llvm/llvm-cxxfilt
[ -x "$demangle" ] || demangle=c++filt  # ROCm 7.2 comes without llvm-cxxfilt
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

"$llvm/llvm-objcopy" --dump-section .hip_fatbin="$tmp/fatbin" "$file" "$tmp/rest"
"$llvm/clang-offload-bundler" --type=o --unbundle --input="$tmp/fatbin" --output="$tmp/device.o" \
  --targets="hipv4-amdgcn-amd-amdhsa--$arch"
"$llvm/llvm-readelf" --file-header --notes "$tmp/device.o" > "$tmp/info"
grep -m1 "Flags:" "$tmp/info"
grep -q "amdhsa.target:.*$arch" "$tmp/info" || { echo "no $arch code in $file" >&2; exit 1; }

printf '%8s %8s %6s %6s %7s %5s  %s\n' args_B scratch_B vgprs sgprs spills wave kernel
awk '
  /^    \.kernarg_segment_size:/       { args = $2 }
  /^    \.name:/                       { name = $2 }
  /^    \.private_segment_fixed_size:/ { scratch = $2 }
  /^    \.sgpr_count:/                 { sgprs = $2 }
  /^    \.sgpr_spill_count:/           { spills = $2 }
  /^    \.vgpr_count:/                 { vgprs = $2 }
  /^    \.vgpr_spill_count:/           { spills += $2 }
  /^    \.wavefront_size:/ { printf "%8d %8d %6d %6d %7d %5d  %s\n", args, scratch, vgprs, sgprs, spills, $2, name }
' "$tmp/info" | "$demangle" | sed 's/(anonymous namespace):://g; s/(.*//; s/ void / /' | awk '$7 ~ /^qsim::/' | sort -k7
