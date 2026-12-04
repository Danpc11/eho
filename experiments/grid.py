"""Launches the paper's experiment grid on the cluster: 10 seeds, one GPU per job.

    PYTHONPATH=. python3 experiments/grid.py --gpus 0,1,2,3 --seeds 0-9               # trial
    PYTHONPATH=. python3 experiments/grid.py --gpus 0,1,2,3 --seeds 0-9 --definitive  # for the paper

Each job runs with EHO_DEVICE=cuda:<g> and writes its JSON to the CAMPAIGN folder
(runs/v<version>/ by default, or --output). results/ is not used: it holds the results of
earlier versions, which used to make the grid skip seeds and mix versions (v0.10.1).
Jobs that already have a JSON in the campaign folder are skipped (it can be relaunched after an interruption).

--definitive requires a confirmed preregistration and a repository with no pending changes, and takes the
seeds from the preregistration. Blood is trained with cosine decay (--rate-blood), as in v0.9.1.
No queue manager: run it inside tmux.  Afterwards:  python3 analysis/stats.py --dir <folder>
"""
import argparse
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
STOPPING = "greedy_value,colony_v08,colony_measured"
# experiment -> (script, output template, has rate suffix, extra arguments, extra environment)
EXPERIMENTS = {
    "novelty": ("exp_novelty.py", "novelty_{d}{t}_s{s}.json", True, [], {}),
    "few_shot": ("exp_few_shot.py", "few_shot_{d}{t}_s{s}.json", True, [], {}),
    "baselines": ("exp_baselines.py", "baselines_{d}{t}_s{s}.json", True, [], {}),
    "system": ("exp_system_over_predictor.py", "system_{d}{t}_s{s}.json", True, [], {}),
    "efficiency": ("exp_efficiency.py", "efficiency_{d}{t}_s{s}.json", True, [], {}),
    "budget": ("exp_budget.py", "budget_{d}_s{s}.json", False, [], {}),
    "stopping": ("exp_budget.py", "budget_{d}_s{s}_" + STOPPING.replace(",", "-") + "_exhaust2.json", False,
               [STOPPING], {"EHO_EXHAUST": "2"}),
    "abstention": ("exp_abstention.py", "abstention_{d}_s{s}.json", False, [], {}),
    "bayes_memory": ("exp_bayes_memory.py", "bayes_memory_{d}_s{s}.json", False, [], {}),
    "twin_bayes": ("exp_twin_bayes.py", "twin_bayes_{d}{t}_s{s}.json", True, [], {}),
    "composite": ("exp_composite_rule.py", "composite_{d}{t}_s{s}.json", True, [], {}),   # v0.11.1: H3
    "collective_prediction": ("exp_collective_prediction.py", "collective_prediction_{d}_s{s}.json", False, [], {}),
}


def rank(txt):
    if "-" in txt:
        a, b = txt.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in txt.split(",")]


def main():
    from eho import __version__
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--experiments", default=",".join(EXPERIMENTS))
    ap.add_argument("--domains", default="blood,burgers1d,advdiff1d")
    ap.add_argument("--epochs", default="20")
    ap.add_argument("--output", default=f"runs/v{__version__}")
    ap.add_argument("--rate-blood", default="cosine", choices=["cosine", "constant"])
    ap.add_argument("--definitive", action="store_true")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads per job (total = threads x GPUs)")
    a = ap.parse_args()
    seeds = rank(a.seeds)
    if a.definitive:
        from eho.preregistration import require_confirmed
        from eho.provenance import provenance
        seeds = list(require_confirmed()["seeds"])
        os.environ["EHO_DEFINITIVE"] = "1"
        provenance()                                  # fails here, before launching, if git is not clean
    output = Path(a.output)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    gpus = a.gpus.split(",")
    tail = []
    for e, d, s in itertools.product(a.experiments.split(","), a.domains.split(","), seeds):
        script, template, with_rate, extra, env_extra = EXPERIMENTS[e]
        rate = a.rate_blood if d == "blood" else "constant"
        dest = output / template.format(d=d, s=s, t="cos" if (with_rate and rate == "cosine") else "")
        if not dest.exists():
            tail.append((e, d, s, script, extra, {**env_extra, "EHO_RATE": rate}))
    print(f"{len(tail)} pending jobs on {len(gpus)} GPUs; results in {output}", flush=True)
    active, failed = {}, []
    while tail or active:
        for g in gpus:
            if g not in active and tail:
                e, d, s, script, extra, env_extra = tail.pop(0)
                env = {**os.environ, **env_extra, "EHO_DEVICE": f"cuda:{g}" if g != "cpu" else "cpu",
                       "PYTHONPATH": ".", "EHO_RESULTS": str(output), "EHO_THREADS": str(a.threads),
                       "OMP_NUM_THREADS": str(a.threads), "MKL_NUM_THREADS": str(a.threads)}
                cmd = [sys.executable, f"experiments/{script}", d, str(s), a.epochs, *extra]
                log = open(output / "logs" / f"{e}_{d}_s{s}.log", "w")
                active[g] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), (e, d, s), log)
                print(f"GPU {g}: {e} {d} s{s}", flush=True)
        for g, (p, job, log) in list(active.items()):
            if p.poll() is not None:
                log.close()
                print(f"GPU {g}: finished {job} (code {p.returncode})", flush=True)
                if p.returncode != 0:
                    failed.append(job)
                del active[g]
        time.sleep(5)
    if failed:                                       # previously a failure went unnoticed among the messages
        print(f"\n{len(failed)} jobs FAILED (see {output}/logs): {failed}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
