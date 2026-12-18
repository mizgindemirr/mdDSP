#!/usr/bin/env bash
# Shows whether a GCC/Clang compiler omits new-expression allocations
# (Phase 9.7, CI-013, CI-021). tests/alloc/elision_probe.cpp holds eight
# one-line functions; each is compiled into its own object file (-DPROBE=i)
# at the given optimisation level, and the probe reports:
#
#   object  undefined references to a global operator new (_Znwm, _Znam and
#           their align_val_t / nothrow forms) in that object, from `nm -u`.
#           This is the result: it does not depend on assembly syntax.
#   asm     instructions in the assembly that name such a symbol, any
#           mnemonic (call, callq, jmp, bl, b, ...): a cross-check.
#   ir      (Clang only) calls to such a function in the LLVM IR.
#
# The first version parsed assembly for "call" followed by whitespace and so
# missed Clang's "callq" on x86-64, reporting 0 for every probe (CI-021).
# Fails if an *_escaped probe has no reference in its object file (the
# allocation tests rely on escape() keeping the allocation), or if the
# columns disagree about whether an allocation is present.
#
#   tools/alloc-elision-probe.sh <c++ compiler> [-O level]   (default -O3)
set -euo pipefail
cxx="${1:?usage: $0 <c++ compiler> [-O level]}"
opt="${2:--O3}"
root="$(cd "$(dirname "$0")/.." && pwd)"
src="$root/tests/alloc/elision_probe.cpp"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
names=(scalar_unescaped array_unescaped aligned_unescaped nothrow_unescaped
       scalar_escaped array_escaped aligned_escaped nothrow_escaped)
alloc='_Zn[wa][jmy]'
is_clang=0
if "$cxx" --version | grep -qi clang; then is_clang=1; fi
echo "compiler: $("$cxx" --version | head -1); target: $("$cxx" -dumpmachine); $opt"
printf '  %-26s %7s %5s %4s\n' probe object asm ir
bad=0
for i in "${!names[@]}"; do
    n=$((i + 1)); name="probe_${names[$i]}"
    "$cxx" -std=c++20 "$opt" -DPROBE=$n -c -o "$work/$n.o" "$src"
    obj=$(nm -u "$work/$n.o" | grep -cE "$alloc" || true)
    "$cxx" -std=c++20 "$opt" -DPROBE=$n -S -o "$work/$n.s" "$src"
    asm=$(grep -E "^[[:space:]]+[a-z]+[[:space:]]+[^[:space:]]*$alloc" "$work/$n.s" | grep -vE '^[[:space:]]*\.' | grep -c . || true)
    ir="-"
    if [ "$is_clang" = 1 ]; then
        "$cxx" -std=c++20 "$opt" -DPROBE=$n -S -emit-llvm -o "$work/$n.ll" "$src"
        ir=$(grep -E "(call|invoke)[^@]*@_Zn[wa][jmy]" "$work/$n.ll" | grep -c . || true)
    fi
    printf '  %-26s %7s %5s %4s\n' "$name" "$obj" "$asm" "$ir"
    if [[ $name == *_escaped ]] && [ "$obj" -eq 0 ]; then bad=1; fi
    if { [ "$obj" -gt 0 ] && [ "$asm" -eq 0 ]; } || { [ "$obj" -eq 0 ] && [ "$asm" -gt 0 ]; } ||
       { [ "$ir" != "-" ] && { { [ "$obj" -gt 0 ] && [ "$ir" -eq 0 ]; } || { [ "$obj" -eq 0 ] && [ "$ir" -gt 0 ]; }; }; }; then
        echo "  ^ the object, assembly and IR disagree for $name"; bad=2
    fi
done
echo "allocation references in the escaped scalar probe's assembly:"
grep -nE "$alloc" "$work/5.s" | grep -vE ':[[:space:]]*\.' | sed 's/^/    /' || echo "    (none)"
if [ "$bad" = 1 ]; then echo "FAIL: an escaped allocation was omitted"; exit 1; fi
if [ "$bad" = 2 ]; then echo "FAIL: the columns disagree; the probe cannot be trusted"; exit 1; fi
