"""
Corrected main matrix: 9 selection strategies x 15 seeds, n=20, k=8, Dir(0.1).

Replaces every federated figure produced before 2026-11-02, all of which are
void: load_and_prepare previously mean-imputed structurally absent cells, which
made the category a deterministic function of the missingness pattern (a random
forest on the mask alone scored macro-F1 1.0000). Features are now zero-filled.

PER-CLASS FLOOR IS LEFT ON (min_samples=20, the original setting).
A no-floor run was tested and rejected: with the floor off, FileInfector and
Trojan_Banker score F1 = 0.000 in almost every round and macro-F1 oscillates by
20 points between consecutive rounds without converging by round 50. The floor
is also binary in effect: a floor of 1 already forces every client to hold every
class, so there is no intermediate setting. Consequently cov(S) is constant here
and the coverage term cannot influence selection; that is a reported finding,
not an oversight.

ORDERING IS SEED-FIRST so the matrix completes in usable waves: after all nine
methods finish seed 42, 123, 456, 789 and 2024 you hold a complete 5-seed
result and can stop at a clean boundary.

Results go to results/corrected/ so nothing prior is overwritten.
"""

import subprocess, sys, os, time

BASE         = r"C:\Users\Dspike\Documents\FL-AdroidMaLD"
SCRIPT       = os.path.join(BASE, 'run_experiment_20c_dir01.py')
RESULTS_BASE = os.path.join(BASE, 'results', 'corrected')
LOG_DIR      = os.path.join(RESULTS_BASE, '_logs')

SEEDS        = [42, 123, 456, 789, 2024, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
METHODS      = ['fedavg_all', 'random8', 'oort8', 'poco8',
                'divfl8', 'greedy8', 'gwo8', 'pso8', 'aoa8']
MIN_SAMPLES  = 20          # floor ON, as in the original experiments
N_WORKERS    = 4           # ~2 GB GPU each; card has 16 GB
LAM, DELTA   = 0.2, 0.3

os.makedirs(LOG_DIR, exist_ok=True)

jobs = []
for seed in SEEDS:                      # seed-first
    for method in METHODS:
        rdir = os.path.join(RESULTS_BASE, method, 'seed%d' % seed)
        done_marker = os.path.join(rdir, '%s_seed%d_rounds.csv' % (method, seed))
        jobs.append((seed, method, rdir, done_marker))

total = len(jobs)
print("=" * 70)
print(" CORRECTED MATRIX | %d methods x %d seeds = %d runs | %d workers"
      % (len(METHODS), len(SEEDS), total, N_WORKERS))
print(" zero-filled features | floor ON (min_samples=%d) | n=20 k=8 Dir(0.1)" % MIN_SAMPLES)
print("=" * 70, flush=True)

t0 = time.time()
queue = list(jobs)
running = []          # (proc, seed, method, logfile)
completed, failed = 0, []


def launch(job):
    seed, method, rdir, _ = job
    os.makedirs(rdir, exist_ok=True)
    lf = open(os.path.join(LOG_DIR, '%s_seed%d.log' % (method, seed)), 'w')
    p = subprocess.Popen(
        [sys.executable, SCRIPT,
         '--method', method, '--seed', str(seed),
         '--distribution', 'Dir_0.1', '--k_select', '8',
         '--min_samples', str(MIN_SAMPLES),
         '--lam', str(LAM), '--delta', str(DELTA),
         '--results_dir', rdir],
        cwd=BASE, stdout=lf, stderr=subprocess.STDOUT)
    return (p, seed, method, lf)


while queue or running:
    while queue and len(running) < N_WORKERS:
        job = queue.pop(0)
        if os.path.exists(job[3]):
            completed += 1
            print("[%d/%d] %-12s seed=%-5d (cached)" % (completed, total, job[1], job[0]), flush=True)
            continue
        running.append(launch(job))
        print("  -> start %-12s seed=%-5d  (%d running)"
              % (running[-1][2], running[-1][1], len(running)), flush=True)

    time.sleep(5)
    still = []
    for (p, seed, method, lf) in running:
        rc = p.poll()
        if rc is None:
            still.append((p, seed, method, lf))
        else:
            lf.close()
            completed += 1
            el = (time.time() - t0) / 60.0
            rate = el / max(completed, 1)
            eta = rate * (total - completed)
            tag = "OK " if rc == 0 else "FAIL rc=%d" % rc
            if rc != 0:
                failed.append((method, seed, rc))
            print("[%d/%d] %-12s seed=%-5d %s | %.0fm elapsed, ETA %.1fh"
                  % (completed, total, method, seed, tag, el, eta / 60.0), flush=True)
    running = still

print("\n" + "=" * 70)
print(" FINISHED %d runs in %.2f h | failures: %d"
      % (total, (time.time() - t0) / 3600.0, len(failed)), flush=True)
for f in failed:
    print("   FAILED:", f)
