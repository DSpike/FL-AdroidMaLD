"""
Discriminability probe: is there ANY participation rate at which client-selection
strategies can be told apart on this task?

MOTIVATION. On the corrected 15-seed matrix at k=8 of 20 clients (40% participation)
the between-method spread of mean macro-F1 is 3.31 points while the within-method
seed variation is 3.33 points, a ratio of 1.00. At that ratio no selection method
is distinguishable from any other, however it is derived, so designing a new one is
pointless until a regime with resolving power is found.

The related-work argument in the paper is that selection advantages shrink as k/n
grows, because the selected set approaches the full population. This probe tests
that directly by lowering participation:

    k = 2 of 20  -> 10% participation
    k = 4 of 20  -> 20% participation
    (k = 8 of 20 -> 40%, already measured at 15 seeds)

OUTPUT. One number per regime: between-method spread of means divided by mean
within-method seed standard deviation. Above roughly 2 means a 1 to 2 point effect
could be resolved and a method is worth designing. Near 1 means it cannot, and the
null stands at every participation rate tested.

Four methods spanning the families: uniform random, per-client utility ranking
(Oort), and two metaheuristics over the subset-level fitness (GWO, AO).

Results go to results/probe_k/. Two workers, corrected features, floor on.
"""

import subprocess, sys, os, time

BASE         = r"C:\Users\Dspike\Documents\FL-AdroidMaLD"
SCRIPT       = os.path.join(BASE, 'run_experiment_20c_dir01.py')
RESULTS_BASE = os.path.join(BASE, 'results', 'probe_k')
LOG_DIR      = os.path.join(RESULTS_BASE, '_logs')

SEEDS      = [42, 123, 456, 789, 2024]
METHODS    = ['random8', 'oort8', 'gwo8', 'aoa8']
K_VALUES   = [2, 4]
N_WORKERS  = 2
LAM, DELTA = 0.2, 0.3

os.makedirs(LOG_DIR, exist_ok=True)

jobs = []
for k in K_VALUES:                     # regime-first, so each k completes as a block
    for seed in SEEDS:
        for method in METHODS:
            rdir = os.path.join(RESULTS_BASE, 'k%d' % k, method, 'seed%d' % seed)
            marker = os.path.join(rdir, '%s_seed%d_rounds.csv' % (method, seed))
            jobs.append((k, seed, method, rdir, marker))

total = len(jobs)
print("=" * 70)
print(" DISCRIMINABILITY PROBE | k in %s | %d methods x %d seeds = %d runs"
      % (K_VALUES, len(METHODS), len(SEEDS), total))
print(" corrected features | floor ON | n=20 | Dir(0.1) | %d workers" % N_WORKERS)
print("=" * 70, flush=True)

t0, queue, running = time.time(), list(jobs), []
completed, failed = 0, []


def launch(job):
    k, seed, method, rdir, _ = job
    os.makedirs(rdir, exist_ok=True)
    lf = open(os.path.join(LOG_DIR, 'k%d_%s_seed%d.log' % (k, method, seed)), 'w')
    p = subprocess.Popen(
        [sys.executable, SCRIPT,
         '--method', method, '--seed', str(seed),
         '--distribution', 'Dir_0.1',
         '--k_select', str(k),
         '--min_samples', '20',
         '--split', 'random',
         '--lam', str(LAM), '--delta', str(DELTA),
         '--results_dir', rdir],
        cwd=BASE, stdout=lf, stderr=subprocess.STDOUT)
    return (p, k, seed, method, lf)


while queue or running:
    while queue and len(running) < N_WORKERS:
        job = queue.pop(0)
        if os.path.exists(job[4]):
            completed += 1
            print("[%d/%d] k=%d %-9s seed=%-5d (cached)"
                  % (completed, total, job[0], job[2], job[1]), flush=True)
            continue
        running.append(launch(job))

    time.sleep(5)
    still = []
    for (p, k, seed, method, lf) in running:
        rc = p.poll()
        if rc is None:
            still.append((p, k, seed, method, lf))
            continue
        lf.close()
        completed += 1
        el = (time.time() - t0) / 60.0
        eta = (el / max(completed, 1)) * (total - completed)
        if rc != 0:
            failed.append((k, method, seed, rc))
        print("[%d/%d] k=%d %-9s seed=%-5d %s | %.0fm elapsed, ETA %.1fh"
              % (completed, total, k, method, seed,
                 "OK " if rc == 0 else "FAIL rc=%d" % rc, el, eta / 60.0), flush=True)
    running = still

print("\n" + "=" * 70)
print(" FINISHED %d runs in %.2f h | failures: %d"
      % (total, (time.time() - t0) / 3600.0, len(failed)), flush=True)
for f in failed:
    print("   FAILED:", f)
