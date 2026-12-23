"""
Family-disjoint matrix: the same 9 strategies x 15 seeds as run_corrected_matrix.py,
evaluated under the FAMILY-DISJOINT protocol instead of a stratified random split.

WHY. The 164 malware families in CCCS-CIC-AndMal-2020 are nested inside its 12
categories, so a random row split leaves close relatives of nearly every test
sample in training. Measured centrally, that inflates results by 11.5 points of
macro-F1 for gradient boosting and 34.6 points for a 1-NN lookup that does no
training at all. This run asks whether the same holds federated.

The family partition is a function of the seed, so averaging over the 15 seeds
averages over 15 different partitions. The realised test fraction therefore
varies (19.5% to 32.6% observed centrally); that variance is reported, not
suppressed, because it is evidence that family-level generalisation on this
dataset is poorly conditioned.

Expect substantially lower numbers: a single smoke run gave macro-F1 0.5574
against 0.7980 for the same method and seed under the random split.

Results go to results/family_disjoint/.
"""

import subprocess, sys, os, time

BASE         = r"C:\Users\Dspike\Documents\FL-AdroidMaLD"
SCRIPT       = os.path.join(BASE, 'run_experiment_20c_dir01.py')
RESULTS_BASE = os.path.join(BASE, 'results', 'family_disjoint')
LOG_DIR      = os.path.join(RESULTS_BASE, '_logs')

SEEDS        = [42, 123, 456, 789, 2024, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
METHODS      = ['fedavg_all', 'random8', 'oort8', 'poco8',
                'divfl8', 'greedy8', 'gwo8', 'pso8', 'aoa8']
MIN_SAMPLES  = 20          # floor ON, as in the original experiments
N_WORKERS    = 2           # ~2 GB GPU each; card has 16 GB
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
print(" FAMILY-DISJOINT MATRIX | %d methods x %d seeds = %d runs | %d workers"
      % (len(METHODS), len(SEEDS), total, N_WORKERS))
print(" zero-filled | floor ON | FAMILY-DISJOINT holdout | n=20 k=8 Dir(0.1)")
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
         '--split', 'family_disjoint',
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
