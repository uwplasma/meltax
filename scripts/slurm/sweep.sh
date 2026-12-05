#!/bin/bash
#SBATCH -C gpu -q regular -N 1 --gpus-per-node=4 -t 02:00:00 -J alloybot_sweep
#SBATCH -o logs/%x-%j.out
# Run independent cases, one per GPU, on every GPU of the allocation.
#
#   sbatch -A <gpu account> [-N nodes] [-t hh:mm:ss] scripts/slurm/sweep.sh cases.txt
#
# cases.txt: one case per line (blank lines and # comments skipped), either `name|arguments of scripts/run_arc.py`
# (the format of results/arc/production_cases.txt) or the arguments of `python`:
#   ab_t25|alloybot_4x115 200 4000 tilt=25
#   run_pool.py case steady_4x115_h1e4 48
# Workers take the next unclaimed line (mkdir lock), so long and short cases mix without idle GPUs. A line that
# finished in an earlier job (marker logs/<list>/done.<name>) is skipped, so a timed-out sweep resumes when resubmitted;
# run one job per list at a time.
# Outputs go where the run scripts put them (results/arc, results/pool, relative to the repository); each case's
# stdout goes to logs/<list>/<name or line number>.log. Environment: ALLOYBOT_ENV (venv), ALLOYBOT_DIR (repository), WORKERS (default: all GPUs).
set -u
list=$(realpath "$1")
env=${ALLOYBOT_ENV:?set ALLOYBOT_ENV to the venv (see docs/hpc.md)}
cd "${ALLOYBOT_DIR:-$SLURM_SUBMIT_DIR}"
state=logs/$(basename "$list" .txt); claims=$state/claims.$SLURM_JOB_ID; mkdir -p "$claims"
mapfile -t cases < <(grep -v -e '^\s*#' -e '^\s*$' "$list")
gpus=${SLURM_GPUS_ON_NODE:-4}; workers=${WORKERS:-$(( SLURM_JOB_NUM_NODES * gpus ))}
mem=""; [ "$gpus" -gt 1 ] && mem="--mem=$(( 220 / gpus ))G"  # steps sharing a node must not each claim all of its memory
echo "$(date -Is) ${#cases[@]} cases, $workers workers on $SLURM_JOB_NUM_NODES node(s)"

worker() {  # runs on the batch node; each case is its own one-GPU job step
  for i in "${!cases[@]}"; do
    line=${cases[$i]}; name=$i
    if [[ $line == *"|"* ]]; then name=${line%%|*}; line="scripts/run_arc.py ${line#*|}"; fi
    [ -e "$state/done.$name" ] && continue
    mkdir "$claims/$name" 2>/dev/null || continue
    t0=$(date +%s)
    srun -N 1 -n 1 -c 32 --gpus=1 $mem --exact \
      bash -c ". $env/bin/activate; PYTHONPATH=. XLA_PYTHON_CLIENT_PREALLOCATE=false exec python $line" > "$state/$name.log" 2>&1
    rc=$?; t1=$(date +%s)
    echo "$(date -Is) rc=$rc wall=$((t1 - t0))s $name: $line" | tee -a "$state/summary.txt"
    [ $rc -eq 0 ] && touch "$state/done.$name"
  done
}
for w in $(seq "$workers"); do worker & sleep 2; done
wait
echo "$(date -Is) sweep finished"
