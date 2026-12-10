"""Mean and standard deviation over the seeded runs (run_experiments.py --seed K).

Reads   <raw>/<dataset>/fullRes-seed<K>_<stamp>.json   (the most recent file of every seed)
Writes  <raw>/<dataset>/fullRes-seedagg.json           the schema of fullRes, with the mean over
        the seeds in "averages", "maxVec", "steadyVec" and "runtime", the standard deviation in
        "<metric>_std", and "num_seeds".

    python aggregate_seeds.py [--raw-dir results/raw] [DATASET ...]   (default: guns math_tech tech_mil)
"""
import argparse
import glob
import json
import os
import re

import numpy as np

from plot_style import RAW_DIR

METRICS = ["averages", "maxVec", "steadyVec"]
META = {"All-Algos", "Dataset", "seed"}
SEEDED = ["guns", "math_tech", "tech_mil"]


def latest_per_seed(raw, data):
    """{K: the most recent fullRes-seed<K>_<stamp>.json}."""
    per_seed = {}
    for f in sorted(glob.glob(os.path.join(raw, data, "fullRes-seed*_*.json"))):
        per_seed[int(re.search(r"fullRes-seed(\d+)_", f).group(1))] = f
    return per_seed


def load_runs(raw, data):
    per_seed = latest_per_seed(raw, data)
    runs = []
    for k in sorted(per_seed):
        with open(per_seed[k]) as fil:
            runs.append(json.load(fil))
    return sorted(per_seed), runs


def aggregate(runs):
    out = {"num_seeds": len(runs), "All-Algos": runs[0]["All-Algos"], "Dataset": runs[0]["Dataset"]}
    for algo in (a for a in runs[0] if a not in META):
        res = {"kvect": runs[0][algo]["kvect"], "algo": runs[0][algo].get("algo", algo),
               "runtime": float(np.mean([float(r[algo]["runtime"]) for r in runs]))}
        for m in METRICS:
            if m not in runs[0][algo]:
                continue
            vals = np.array([r[algo][m] for r in runs], dtype=float)  # seeds x budgets
            res[m] = vals.mean(axis=0).tolist()
            res[m + "_std"] = vals.std(axis=0).tolist()
        out[algo] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", default=SEEDED)
    ap.add_argument("--raw-dir", default=RAW_DIR)
    a = ap.parse_args()
    for data in a.datasets:
        seeds, runs = load_runs(a.raw_dir, data)
        if not runs:
            raise SystemExit("%s: no fullRes-seed*.json in %s" % (data, a.raw_dir))
        agg = aggregate(runs)
        path = os.path.join(a.raw_dir, data, "fullRes-seedagg.json")
        with open(path, "w") as fil:
            json.dump(agg, fil)
        print("%s: %d seeds %s -> %s" % (data, len(runs), seeds, path))


if __name__ == "__main__":
    main()
