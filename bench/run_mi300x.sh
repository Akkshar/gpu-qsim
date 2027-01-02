#!/usr/bin/env bash
# Everything in "First hours on a rented MI300X" (docs/dev-notes/HIP.md), unattended. Stops at the first
# failure. Results, logs and results.tar.gz go into one directory under bench/results/.
#
#   bash bench/run_mi300x.sh [--out DIR] [--stage a,b] [--smoke] [--exe PATH]
#
#   --out DIR     results directory (default bench/results/mi300x-<UTC time>). Give the same one again
#                 to resume: stages that finished there are skipped.
#   --stage a,b   only these of: env,build,correct,bandwidth,costs,untuned,large,kernels (run in that order)
#   --smoke       tiny sizes, to rehearse the script (for example in AMD's emulator); not measurements
#   --exe PATH    use this qsim_cli and skip the build; qsim_tests and bwprobe are taken from beside it
#
# It installs nothing with apt and never shuts the machine down.
set -euo pipefail

ALL_STAGES="env build correct bandwidth costs untuned large kernels"
usage() { sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//'; }

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=""
STAGES=""
SMOKE=0
EXE=""
while [ $# -gt 0 ]; do
  case $1 in
    --out | --stage | --exe)
      [ $# -ge 2 ] || { echo "$1 needs a value" >&2; exit 2; }
      case $1 in
        --out) OUT=$2 ;;
        --stage) STAGES=${2//,/ } ;;
        --exe) EXE=$2 ;;
      esac
      shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    -h | --help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
for s in $STAGES; do
  case " $ALL_STAGES " in
    *" $s "*) ;;
    *) echo "unknown stage: $s (stages: $ALL_STAGES)" >&2; exit 2 ;;
  esac
done
[ -n "$STAGES" ] || STAGES=$ALL_STAGES

SKIP_BUILD=0
if [ -n "$EXE" ]; then
  [ -x "$EXE" ] || { echo "--exe: $EXE is not an executable file" >&2; exit 2; }
  EXE=$(cd "$(dirname "$EXE")" && pwd)/$(basename "$EXE")
  SKIP_BUILD=1
else
  EXE=$REPO/build/Release/qsim_cli
fi
BIN=$(dirname "$EXE")

[ -n "$OUT" ] || OUT=$REPO/bench/results/mi300x-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT/logs"
OUT=$(cd "$OUT" && pwd)
MODE=full
[ "$SMOKE" = 0 ] || MODE=smoke
if [ -f "$OUT/mode" ] && [ "$(cat "$OUT/mode")" != "$MODE" ]; then
  echo "$OUT holds a $(cat "$OUT/mode") run; a $MODE run needs another --out" >&2
  exit 2
fi
echo "$MODE" > "$OUT/mode"
cd "$REPO"

# ---- ROCm: $ROCM_PATH, /opt/rocm, or the newest /opt/rocm/core-* or /opt/rocm-*
find_rocm() {
  local dir
  for dir in "${ROCM_PATH:-}" /opt/rocm $(printf '%s\n' /opt/rocm/core-* | sort -rV) $(printf '%s\n' /opt/rocm-* | sort -rV); do
    if [ -n "$dir" ] && [ -x "$dir/lib/llvm/bin/clang++" ]; then
      echo "$dir"
      return
    fi
  done
}
ROCM=$(find_rocm)
if [ -n "$ROCM" ]; then
  export ROCM_PATH=$ROCM
  export LD_LIBRARY_PATH=$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export PATH=$PATH:$ROCM/bin
fi

# ---- sizes
if [ "$SMOKE" = 1 ]; then
  CHECK_ARGS=(--circuits 5 --max-qubits 8)
  BW_QUBITS=(14 15 16)
  COST_ARGS=(--qubits 12 --seconds 0)
  RUNS_ARGS=(--qubits 10 --circuits qaoa --fuse 0 --reps 1 --rounds 1)
  SWEEP_ARGS=(--qubits 12 --targets "0,11" --count 4 --reps 1)
  AB_ARGS=(--qubits 12 --targets "0,11" --count 4 --reps 1 --rounds 2)
  FUSION_ARGS=(--qubits 10 --reps 1)
  LARGE_F32=10,11
  LARGE_F64=9,10
  SHOTS_QUBITS=10
else
  CHECK_ARGS=(--circuits 200)
  BW_QUBITS=(28 30 32)
  COST_ARGS=(--qubits 30)
  RUNS_ARGS=(--qubits 30 --circuits qft,layered,qaoa --fuse 0,5 --reps 3 --rounds 5)
  SWEEP_ARGS=(--qubits 30)
  AB_ARGS=(--qubits 30 --targets "0,3,8,15,22,29" --reps 3 --rounds 10)
  FUSION_ARGS=(--qubits 30)
  LARGE_F32=33,34
  LARGE_F64=32,33
  SHOTS_QUBITS=34
fi

# ---- logging: every command goes to the terminal and to a log, without private names and paths
scrub() { python3 "$REPO/bench/common.py" scrub; }

run() { # run <log name> <command...>
  local name=$1 log rc=0
  shift
  log=$OUT/logs/$name.log
  printf '$ %s\n' "$*" | scrub | tee -a "$log"
  "$@" 2>&1 | scrub | tee -a "$log" || rc=$?
  if [ "$rc" != 0 ]; then
    echo "FAILED (exit $rc) in stage $STAGE: see $log" >&2
    exit "$rc"
  fi
}

# ---- amd-smi metric every 5 s while stages run
MONITOR=""
start_monitor() {
  command -v amd-smi > /dev/null || return 0
  (
    pid=""
    trap '[ -z "$pid" ] || kill "$pid" 2> /dev/null; exit 0' TERM
    while true; do
      { date -u; amd-smi metric || echo "amd-smi exit $?"; } 2>&1 | scrub >> "$OUT/logs/amd-smi-metric.log"
      sleep 5 &
      pid=$!
      wait "$pid"
    done
  ) > /dev/null 2>&1 &
  MONITOR=$!
}
stop_monitor() {
  [ -n "$MONITOR" ] || return 0
  kill "$MONITOR" 2> /dev/null || true # it may already be gone
  wait "$MONITOR" 2> /dev/null || true
  MONITOR=""
}

archive() {
  local tmp
  stop_monitor # tar fails on a file that changes while it reads it
  tmp=$(mktemp)
  tar -C "$OUT" --owner=0 --group=0 --numeric-owner --exclude='./results.tar.gz*' -czf "$tmp" .
  mv "$tmp" "$OUT/results.tar.gz"
  (cd "$OUT" && sha256sum results.tar.gz > results.tar.gz.sha256)
  echo
  echo "Copy the results from your own computer (fill in USER and HOST):"
  echo "  scp 'USER@HOST:$OUT/results.tar.gz*' ."
  echo "  sha256sum -c results.tar.gz.sha256"
  echo "SHA-256: $(cut -d' ' -f1 "$OUT/results.tar.gz.sha256")"
}

STAGE=""
on_exit() {
  local rc=$?
  trap - EXIT
  stop_monitor
  if [ "$rc" != 0 ] && [ -n "$STAGE" ]; then
    echo "Stopped in stage $STAGE with exit code $rc. Logs: $OUT/logs" >&2
    if [ "$STAGE" = correct ] && [ -d tests/failures ]; then
      cp -r tests/failures "$OUT/"
    fi
    archive
  fi
  exit "$rc"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ---- the Python environment (Ubuntu refuses a system-wide pip install)
VENV=$REPO/build/mi300x-venv
PY=$VENV/bin/python
venv_ready() { [ -x "$PY" ] && "$PY" -c "import numpy, qiskit" > /dev/null 2>&1; }
need_venv_module() {
  venv_ready && return 0
  python3 -c "import ensurepip, venv" > /dev/null 2>&1 && return 0
  echo "python3-venv is missing. Install it (sudo apt install python3-venv), then run again with --out $OUT" >&2
  return 1
}
ensure_venv() {
  venv_ready && return 0
  need_venv_module
  run venv python3 -m venv "$VENV"
  run pip "$PY" -m pip install -r tests/requirements.txt
}

# ---- stages
stage_env() {
  local smoke=()
  [ "$SMOKE" = 0 ] || smoke=(--smoke)
  run env python3 bench/common.py env --out "$OUT" "${smoke[@]}"
  need_venv_module
}

stage_build() {
  if [ "$SKIP_BUILD" = 1 ]; then
    echo "skipped: --exe was given"
    return
  fi
  if [ -z "$ROCM" ]; then
    echo "ROCm not found: set ROCM_PATH, or install it under /opt/rocm" >&2
    return 1
  fi
  run configure cmake -S . -B build/Release -DCMAKE_BUILD_TYPE=Release -DQSIM_ENABLE_HIP=ON \
    "-DCMAKE_PREFIX_PATH=$ROCM" "-DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++"
  run build cmake --build build/Release -j
}

stage_correct() {
  local check
  run tests "$BIN/qsim_tests" "[cuda]"
  ensure_venv
  check=("$PY" tests/qiskit_check.py check --backend gpu --exe "$EXE" "${CHECK_ARGS[@]}")
  run qiskit_f64 "${check[@]}" --precision f64
  run qiskit_f64_fuse5 "${check[@]}" --precision f64 --fuse 5
  run qiskit_f32_shuffle "${check[@]}" --precision f32 --kernel shuffle
  run qiskit_f32_direct "${check[@]}" --precision f32 --kernel direct
}

stage_bandwidth() {
  local n best
  : > "$OUT/logs/bwprobe.log"
  for n in "${BW_QUBITS[@]}"; do
    run bwprobe "$BIN/bwprobe" "$n"
  done
  best=$(sed -nE 's/^in-place.* ([0-9.]+) GB\/s.*/\1/p' "$OUT/logs/bwprobe.log" | sort -g | tail -n 1)
  if [ -z "$best" ]; then
    echo "no in-place figure in $OUT/logs/bwprobe.log" >&2
    return 1
  fi
  echo "$best" > "$OUT/ceiling.txt"
  echo "ceiling: $best GB/s"
}

ceiling_args() { # sets CEILING from the bandwidth stage, if it has run
  CEILING=()
  if [ -f "$OUT/ceiling.txt" ]; then
    CEILING=(--ceiling "$(cat "$OUT/ceiling.txt")")
  fi
}

stage_costs() { # are the planner's costs right on this GPU, and do the runs it plans pay off?
  local precision kind name
  for precision in f32 f64; do
    name=costs_$precision
    run "$name" python3 bench/run_costs.py --exe "$EXE" "${COST_ARGS[@]}" --precision "$precision" --json "$OUT/$name.json"
    for kind in runs tiles diagonal; do
      name=ab_${precision}_$kind
      run "$name" python3 bench/fusion_bench.py --exe "$EXE" "${RUNS_ARGS[@]}" --precision "$precision" \
        --ab on,off --ab-what "$kind" --json "$OUT/$name.json"
    done
  done
}

stage_untuned() {
  local precision kernel layout ops name extra
  ensure_venv
  ceiling_args
  for precision in f32 f64; do
    for kernel in auto shuffle direct; do
      for layout in spread consecutive; do
        ops=mat2,mat3,mat4,mat5
        # h and cx have one target, so the kernel and the layout make no difference to them
        [ "$kernel $layout" != "auto spread" ] || ops=h,cx,$ops
        extra=()
        [ "$layout" = spread ] || extra=(--consecutive)
        name=sweep_${precision}_${kernel}_${layout}
        run "$name" "$PY" bench/gpu_sweep.py --exe "$EXE" "${SWEEP_ARGS[@]}" --precision "$precision" \
          --kernel "$kernel" --ops "$ops" "${extra[@]}" "${CEILING[@]}" --json "$OUT/$name.json"
      done
    done
  done
  for precision in f32 f64; do
    run "fusion_$precision" "$PY" bench/fusion_bench.py --exe "$EXE" "${FUSION_ARGS[@]}" --precision "$precision" \
      --fuse 0,2,3,4,5,6 --json "$OUT/fusion_$precision.json"
  done
}

stage_large() {
  local q circuit=$OUT/ghz$SHOTS_QUBITS.qc json=$OUT/shots.json
  ensure_venv
  run verify_f32 "$PY" bench/verify_large.py --exe "$EXE" --qubits "$LARGE_F32" --precision f32 \
    --json "$OUT/verify_f32.json"
  run verify_f64 "$PY" bench/verify_large.py --exe "$EXE" --qubits "$LARGE_F64" --precision f64 \
    --json "$OUT/verify_f64.json"
  {
    echo "qubits $SHOTS_QUBITS"
    echo "h 0"
    for ((q = 0; q < SHOTS_QUBITS - 1; q++)); do echo "cx $q $((q + 1))"; done
  } > "$circuit"
  run shots "$EXE" "$circuit" --gpu --f32 --shots 1000 --reps 1 --json "$json"
  scrub < "$json" > "$json.tmp"
  mv "$json.tmp" "$json"
}

stage_kernels() {
  local precision other name units per_unit
  ensure_venv
  ceiling_args
  for precision in f32 f64; do
    for other in smem shuffle; do
      name=ab_${precision}_direct_$other
      run "$name" "$PY" bench/gpu_sweep.py --exe "$EXE" "${AB_ARGS[@]}" --precision "$precision" --consecutive \
        --ops mat3,mat4,mat5 --ab "direct,$other" "${CEILING[@]}" --json "$OUT/$name.json"
    done
  done
  units=304
  [ ! -f "$OUT/compute_units.txt" ] || units=$(cat "$OUT/compute_units.txt")
  for per_unit in 16 32 64; do
    name=max_blocks_$per_unit
    run "$name" "$PY" bench/gpu_sweep.py --exe "$EXE" "${AB_ARGS[@]}" --precision f32 --consecutive \
      --ops h,cx,mat2,mat3,mat4,mat5 --max-blocks $((per_unit * units)) "${CEILING[@]}" --json "$OUT/$name.json"
  done
}

echo "results: $OUT ($MODE)"
for s in $ALL_STAGES; do
  case " $STAGES " in
    *" $s "*) ;;
    *) continue ;;
  esac
  if [ -f "$OUT/.done-$s" ]; then
    echo "== $s: already done, skipped"
    continue
  fi
  STAGE=$s
  echo
  echo "== $s"
  started=$SECONDS
  start_monitor
  "stage_$s"
  touch "$OUT/.done-$s"
  echo "== $s: done in $((SECONDS - started)) s" | tee -a "$OUT/logs/times.log"
  archive
  STAGE=""
done
echo
echo "All requested stages are done. Copy the results off, check the hash, then destroy the instance."
