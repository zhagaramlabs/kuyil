#!/bin/bash
# Kuyil's size ladder on one GPU box: 3 sizes x 3 seeds, all at once (each run needs well under 2 GB).
#   PYTHON=.venv/bin/python ./run_ladder.sh indictts.pt    -> runs/<size>-s<seed>/{log.jsonl,best.pt,last.pt}, logs runs/*.log
# Totals with the 816,597-parameter vocoder: 1.4m = 1,401,562 (PiVo's sizes), 5m = 4,892,394, 20m = 22,651,402.
set -euo pipefail
PACK=${1:?usage: run_ladder.sh PACK}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}  # 9 runs x torch's default (one thread per core) swamps the CPUs

size_args() {
  case "$1" in
    1.4m) echo "" ;;
    5m)   echo "--width 192 --ff-width 512 --text-layers 8 --decoder-layers 4 --duration-width 128" ;;
    20m)  echo "--width 384 --ff-width 1024 --heads 8 --kv-heads 4 --text-layers 10 --decoder-layers 6 --duration-width 256" ;;
    *)    echo "unknown size: $1" >&2; return 1 ;;
  esac
}

mkdir -p runs
pids=()
names=()
for size in 1.4m 5m 20m; do
  args=$(size_args "$size")
  for seed in 42 43 44; do
    name="$size-s$seed"
    # shellcheck disable=SC2086
    nohup nice -n 10 "${PYTHON:-python}" train.py "$PACK" "runs/$name" --seed "$seed" $args > "runs/$name.log" 2>&1 &
    pids+=("$!")
    names+=("$name")
  done
done

status=0
for i in "${!pids[@]}"; do
  rc=0
  wait "${pids[$i]}" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "RUN FAILED: ${names[$i]} (exit $rc)" >&2
    status=$rc
  fi
done
if [ "$status" -ne 0 ]; then
  echo "Aborting R2 backup because one or more runs failed." >&2
  exit "$status"
fi

grep -h '"epoch"' runs/*.log | tail -n 9 || true
# Keep the results before the pod goes: every run's checkpoints and logs to R2, then verify by checksum.
DEST=${R2_DEST:-r2:zhagaram-data/kuyil/v0/runs}
if ! (rclone copy runs "$DEST" && rclone check runs "$DEST" --one-way); then
  echo "BACKUP FAILED: rerun: rclone copy runs $DEST" >&2
  exit 1
fi
echo "BACKED UP to $DEST"
