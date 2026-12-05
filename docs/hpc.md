# Running on NERSC Perlmutter

The arc (`scripts/run_arc.py`) and pool (`run_pool.py`) models each run one case on one device. Production work is
many independent cases, so the HPC recipe is throughput: one case per A100, four per node, as many nodes as there are
cases. Measured on 2026-12-04 (JAX 0.12.1, float64, commit 72656da); the timings are performance numbers only, the
physics of those runs is superseded.

`$NERSC_GPU_ACCOUNT` is the project's GPU allocation and `$ALLOYBOT_ENV` the Python environment built below (a venv on the shared software file system); set both in your shell.

## Environment (once)

```bash
ssh perlmutter.nersc.gov
module load cray-python/3.12.12
E=$ALLOYBOT_ENV          # shared, fast imports; $PSCRATCH is purged
python3 -m venv $E && . $E/bin/activate
pip install "jax[cuda12]==0.12.1" numpy==2.5.5 scipy==1.18.1 solvax==0.37.1 diffrax optax matplotlib pytest
```

JAX brings its own CUDA 12 libraries (NERSC's JAX page); no `cudatoolkit` or `cudnn` module is needed, and the driver
(580, CUDA 13.2) runs them. The versions match the office workstation. GitHub is not authenticated on Perlmutter, so
copy the repository from a machine that has it (code only, no tokens or keys):

```bash
rsync -az --exclude .git --exclude movies --exclude preprint --exclude figures ./ perlmutter.nersc.gov:$PSCRATCH_REMOTE/alloybot/
```

Check it on a GPU (about 6 min, mostly compilation):

```bash
salloc -A $NERSC_GPU_ACCOUNT -C gpu -q shared_interactive -G 1 -c 32 -t 00:30:00
. $ALLOYBOT_ENV/bin/activate; cd $PSCRATCH/alloybot
PYTHONPATH=. XLA_PYTHON_CLIENT_PREALLOCATE=false python -m pytest -q -m "not slow" tests
PYTHONPATH=. python scripts/run_arc.py hsu200 200 3000      # coarse Hsu 200 A arc, about 1.5 min
```

Project the CPU account has no CPU hours; everything runs on `$NERSC_GPU_ACCOUNT` (`-C gpu`). Remaining hours: `iris`.

## Batch sweep

`scripts/slurm/sweep.sh` runs a list of cases, one per GPU, on all GPUs of the allocation. A list holds the arguments
of `python`, one case per line:

```text
scripts/run_arc.py alloybot_4x115 200 4000 rod_spread=1 tilt=25
scripts/run_arc.py single460 200 4000 rod_spread=1
run_pool.py case steady_4x115_h1e4 48
```

```bash
cd $PSCRATCH/alloybot
sbatch -N 2 -t 01:00:00 scripts/slurm/sweep.sh cases.txt                 # 8 GPUs
sbatch -q shared -N 1 -G 1 -c 32 -t 02:00:00 scripts/slurm/sweep.sh cases.txt   # 1 GPU, charged 1/4 node
squeue --me; cat logs/cases/summary.txt
```

Each GPU worker takes the next unclaimed line, so long and short cases share the GPUs without idling; a line that
finished (marker `logs/<list>/done.N`) is skipped when the list is submitted again, so a sweep that hit its time
limit is resumed by resubmitting it. Run one job per list at a time. Each case is its own one-GPU `srun` step, so
a crash costs one line, not the job.

Outputs land where the run scripts write them, relative to the repository copy: `results/arc/<case>_<um>um[_tag].{json,npz}`
and `results/arc/full/` (all fields), `results/pool/`. Per-case stdout: `logs/<list>/N.log`. Copy back the small
files only:

```bash
rsync -av --exclude full/ perlmutter.nersc.gov:$PSCRATCH_REMOTE/alloybot/results/arc/ results/arc/
```

Keep `full/` on `$PSCRATCH` (purged after 8 weeks without access) or move it to CFS
(`/global/cfs/cdirs/$NERSC_PROJECT/alloybot/`).

## Measured performance

One A100-SXM4-40GB (Perlmutter GPU node), float64, `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Arc: one flow step
(the field solves are amortised over the 25 steps between them) from `bench_arc`-style timing of `advance`; pool: one
SSP-RK3 step of `steady_4x115_h1e4`. Office: RTX A4000 (fp64 at 1/32 rate) shared with other jobs, from the
`wall_seconds / flow_steps` of runs on it, so an upper bound; office pool runs use two pinned CPU cores.

| case | cells | A100 ms/step | A100 device GB | office A4000 ms/step | 32 CPU threads ms/step |
|---|---|---|---|---|---|
| Hsu 200 A, 0.2 mm | 100x100x44 (0.44 M) | 3.9 | 0.43 | 74 | 203 |
| Hsu 200 A, 0.14 mm | 115x115x51 (0.67 M) | 4.6 | 0.58 | 103 | |
| Hsu 200 A, 0.1 mm | 136x136x61 (1.13 M) | 10.7 | 1.08 | 98 | |
| Hsu 200 A, 0.07 mm | 166x166x74 (2.04 M) | 19.5 | 1.86 | | |
| furnace 4 x 115 A, 0.2 mm | 142x142x52 (1.05 M) | 7.6 | 1.09 | 125 | |
| furnace 4 x 115 A, 0.14 mm | 185x185x60 (2.05 M) | 15.6 | 2.06 | 236 | |
| pool n = 32 | 32x32x18 | 0.75 | 0.20 | (2 cores) 10.0 | |
| pool n = 48 | 48x48x28 | 1.10 | 0.29 | | |
| pool n = 64 | 64x64x37 | 1.92 | 0.30 | | |

Compilation is 4.5-5 s for the arc and 6-8 s for the pool, negligible against a run. The rows above were timed at commit
72656da. From commit bf5b485 on, the field solve evaluates Biot-Savart values of A on the outer faces, and memory grows
faster than the cell count (commit e3ba201, start of a run):

| case | cells | A100 ms/step | device peak GB |
|---|---|---|---|
| Hsu 200 A, 0.1 mm (core 1 mm) | 106x106x61 (0.69 M) | 6.1 | 1.05 |
| Hsu 200 A, 0.07 mm (core 1 mm) | 119x119x74 (1.05 M) | 7.5 | 1.88 |
| Hsu 200 A, 0.05 mm (core 1 mm) | 134x134x92 (1.65 M) | 15.0 | 3.70 |
| furnace 4 x 115 A, 0.2 mm | 142x142x52 (1.05 M) | 7.5 | 1.86 |
| furnace 4 x 115 A, 0.14 mm | 185x185x60 (2.05 M) | 16.0 | 5.33 |
| furnace 4 x 115 A, 0.1 mm | 238x238x69 (3.91 M) | 40.1 | 13.7 |
| furnace 4 x 115 A, 0.07 mm | | out of memory (one 28 GiB buffer) | > 40 |

Wall time to steady state, same inputs:

| run | A100 | office A4000 |
|---|---|---|
| `single140 200 3000 rod_spread=1` (commit 72656da, 500 field updates) | 47 s | 513 s |
| `hsu200 200 3000` (commit bf5b485, 1250 updates) | 121 s | |
| `hsu200 200 3000` (commit e3ba201, 750 updates) | 84 s | 459 s |

The pool runs few cells, so the GPU gains less: 13x per step over two CPU cores at n = 32.

Reproducibility: the office and Perlmutter runs of `single140 200 3000 rod_spread=1` (commit 72656da) took the same
number of steps and agree to 5e-9 relative in T_max, u_max, voltage and tip pressure (largest difference among all
scalars: 4.7e-4 relative in the mass residual, itself a 3e-4 quantity). At commit e3ba201, `hsu200 200 3000` on the
office and on Perlmutter: same 750 field updates, T_max, u_max, axis voltage and tip pressure equal to 1e-8, energy
residual -1.7818 % on both; largest difference 1.6e-3 relative in the mass residual.

### Throughput (independent cases, `sweep.sh`)

Workload: identical cases `scripts/run_arc.py alloybot_4x115 200 600 rod_spread=1` (1.05 M cells, 600 field updates,
commit 72656da). Efficiency is cases per hour per GPU relative to one GPU in the `shared` QOS.

| allocation | cases | wall | cases/hour | per GPU | efficiency |
|---|---|---|---|---|---|
| 1 GPU (`shared`) | 4 | 685 s (171-172 s each) | 21.0 | 21.0 | 1 |
| 4 GPUs, 1 node | 16 | 13 done in the 30 min limit | 26 | 6.5 | 0.31 |
| 8 GPUs, 2 nodes | 32 | 22 done in 30 min | 44 | 5.5 | 0.26 |
| 16 GPUs, 4 nodes | 32 | 32 in 20 min | 98 | 6.1 | 0.29 |

These multi-GPU rows measure a defect, now fixed: the first `sweep.sh` launched each step with
`--gpus-per-task=1`, and Slurm then runs only one such step per node at a time (`step creation temporarily
disabled`), so a node did one case at a time and the run time per case includes the wait. A two-GPU test job showed
the same serialisation with `--gpus-per-task=1`, `--gres=gpu:1` and `--mem-per-gpu`, and two steps running at once
with `--gpus=1`, which `sweep.sh` now uses. Production ran as four to six concurrent one-GPU `shared` jobs; identical inputs on different
GPUs took the same time (Hsu 200 A at 0.05 mm, plane and measured anode: 1939 s and 1933 s), so cases do not
interfere and throughput is the number of GPUs times the one-GPU rate.

### Cost per case

Wall time on one A100 (commit 456d0b3, run to the stop test or the update cap). A `shared` job is charged a quarter
node-hour per GPU-hour; a full node in `regular` one node-hour per hour whether or not all four GPUs are busy.

| case | cells | wall | node-hours (`shared`) |
|---|---|---|---|
| Hsu 200 A, 0.2 mm | 0.44 M | 84-132 s | 0.006-0.009 |
| Hsu ladder, 0.1 mm (core 1 mm) | 0.69 M | 260-720 s | 0.02-0.05 |
| Hsu ladder, 0.07 mm | 1.05 M | 560-1140 s | 0.04-0.08 |
| Hsu ladder, 0.05 mm | 1.65 M | 1930-2720 s | 0.13-0.19 |
| furnace 4 x 115 A, 0.2 mm | 1.05 M | 1080-1270 s | 0.08-0.09 |
| furnace 4 x 115 A, 0.14 mm | 2.05 M | 3530 s | 0.25 |
| furnace, thermionic cathodes, 0.2 mm | 1.05 M | 2540-3610 s | 0.18-0.25 |
| single 460 A, 0.2 mm | 0.29 M | 100 s | 0.007 |

The whole 62-case production list is about 15-25 GPU-hours, 4-6 node-hours.

### One case on several GPUs

Not supported, so not measured: `alloybot/arc.py` and `alloybot/pool.py` run each case on one device (no `vmap` over
cases, no sharding, no multi-process or MPI path; SOLVAX is used only for its single-device operators and PCG). The
largest arc grid on one 40 GB A100 is the furnace at 0.1 mm (3.9 M cells, 13.7 GB); 0.07 mm fails to allocate a 28 GiB
buffer, 0.055 mm a 71 GiB one. The buffer is the face-point by block-centre distance array of the Biot-Savart boundary
values (`_boundary_rhs`), which grows as (face cells) x (cells / 512); the 80 GB nodes (`-C "gpu&hbm80g"`) may take
0.07 mm, nothing finer.

## Pitfalls

- `run_arc.py` and `alloybot/pool.py` switch on float64 themselves; float32 is not an option without code changes.
- One case cannot use more than one GPU: there is no domain decomposition or sharding in `alloybot/arc.py` or
  `alloybot/pool.py` (no `vmap`, `pmap`, `shard_map` or SOLVAX distributed calls). More GPUs give more cases per hour,
  not a faster case.
- Steps sharing a node need `--exact`, `--gpus=1` (not `--gpus-per-task=1` or `--gres=gpu:1`, which serialise the
  steps) and a share of the memory (`--mem`); `sweep.sh` does this.
- Do not launch `srun` probes inside a step, and do not key anything on `SLURM_NTASKS` (it is the job's, not the step's).
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` makes the reported device memory the real peak; with preallocation each process
  holds 75 % of the GPU.
- The `debug` and `shared_interactive` QOS count against a per-user job limit shared with every other session on the
  account; `regular` with a short time limit backfills well.

`$PSCRATCH_REMOTE` in the commands above is your scratch directory on Perlmutter (the value of `$PSCRATCH` there).
