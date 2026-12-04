"""
Run every missing paper experiment (CIFAR-10-LT / CIFAR-100-LT) sequentially.

Each run starts from an existing seed config in configs/, then overrides
imb_factor, seed, solver hyperparameters, scheduler and wandb names as needed.
Wandb groups follow the repo convention: the base config's group with the IF
swapped, and wandb_name = <group>_seed<seed>.

Each run writes checkpoints to its own folder (checkpoints/missing_runs/<wandb_name>)
because train.py's checkpoint filenames don't include the IF or solver settings, so
runs would otherwise overwrite each other.

Finished runs are recorded in logs/missing_runs_done.txt and skipped on re-launch,
so you can stop the script and start it again.

Usage:
    python run_missing.py --list                 # print the run plan
    python run_missing.py --dry_run              # print the train.py commands
    python run_missing.py --gpu_id 0             # run everything
    python run_missing.py --only CIFAR100        # only runs whose name contains this text
    python run_missing.py --start 40             # begin at run #40 of the plan
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

from run_configs import build_command, parse_yaml_config

ROOT = os.path.dirname(os.path.abspath(__file__))
DONE_FILE = os.path.join(ROOT, "logs", "missing_runs_done.txt")
ALL_SEEDS = (1, 123, 999)

C10 = "configs/cifar10"
C100 = "configs/cifar100"

# Every run is built from a seed1 config (seed is overridden): some seed123/999
# configs are stale, e.g. cifar100/IF200/mgda_stable/seed123 still holds eps=0.01.
# Each entry: (base config path, optionally with an {IF} placeholder,
#              {IF: seeds to run},
#              overrides for train.py args,
#              group template or None to derive the group from the base config).
# A group template may contain {IF}.
PLAN = [
    # ------------------------------------------------------------------ CIFAR-10-LT
    # ERM / Mean / UPGrad / AMTL
    (f"{C10}/IF100/none/seed1/config.yaml",   {100: [999]},      {}, None),
    (f"{C10}/IF100/mean/seed1/config.yaml",   {100: [999]},      {}, None),
    (f"{C10}/IF100/upgrad/seed1/config.yaml", {100: [123, 999]}, {}, None),
    (f"{C10}/IF100/amtl/seed1/config.yaml",   {100: [123]},      {}, None),

    # MGDA, eps=1e-5, 250 iters (the "logged solver defaults" runs are the same
    # setting; together they only lack IF100 seed 999)
    (f"{C10}/IF50/mgda/seed1/config.yaml", {100: [999]},
     {"mgda_epsilon": 1e-5, "mgda_max_iters": 250}, None),

    # MGDA, eps=0.01, 10 iters
    (f"{C10}/IF50/mgda_10iters_0.01eps/seed1/config.yaml",
     {50: [123, 999], 100: list(ALL_SEEDS), 200: list(ALL_SEEDS)},
     {"mgda_epsilon": 0.01, "mgda_max_iters": 10}, None),

    # MGDA, eps=1e-5, 1 iter
    (f"{C10}/IF50/mgda/seed1/config.yaml",
     {50: list(ALL_SEEDS), 100: [1, 123], 200: list(ALL_SEEDS)},
     {"mgda_epsilon": 1e-5, "mgda_max_iters": 1},
     "CIFAR10_IF{IF}_mgda_maxiter1_1e-5eps"),

    # MGDA, eps=0.1, 10 iters (base is the IF100 config; configs/cifar10/IF50/
    # mgda_10iters_0.1eps actually holds eps=0.01, so it is not used)
    (f"{C10}/IF100/mgda/seed1/config.yaml", {50: list(ALL_SEEDS)},
     {"mgda_epsilon": 0.1, "mgda_max_iters": 10}, None),

    # MGDA-LN / GN / LGN, eps=1e-5, 250 iters (same setting as their
    # "logged solver defaults" runs; together they only lack IF50 seeds 123, 999)
    (f"{C10}/IF50/mgda_ln/seed1/config.yaml",  {50: [123, 999]},
     {"mgda_epsilon": 1e-5, "mgda_max_iters": 250}, None),
    (f"{C10}/IF50/mgda_gn/seed1/config.yaml",  {50: [123, 999]},
     {"mgda_epsilon": 1e-5, "mgda_max_iters": 250}, None),
    (f"{C10}/IF50/mgda_lgn/seed1/config.yaml", {50: [123, 999]},
     {"mgda_epsilon": 1e-5, "mgda_max_iters": 250}, None),

    # MGDA-LN, eps=1e-3, 10 iters
    (f"{C10}/IF50/mgda_ln/seed1/config.yaml",
     {50: list(ALL_SEEDS), 100: [1, 999], 200: list(ALL_SEEDS)},
     {"mgda_epsilon": 1e-3, "mgda_max_iters": 10},
     "CIFAR10_IF{IF}_mgda_ln_maxiter10_1e-3eps"),

    # ----------------------------------------------------------------- CIFAR-100-LT
    # AMTL-Median (no solver args)
    (f"{C100}/IF200/amtl_median/seed1/config.yaml", {200: [999]}, {}, None),

    # MGDA, eps=1e-5, 1 iter, warmup_multistep (160,180)
    (f"{C100}/IF200/mgda/seed1/config.yaml", {200: list(ALL_SEEDS)},
     {"mgda_epsilon": 1e-5, "mgda_max_iters": 1, "mgda_min_eigenvalue_eps": 1e-6},
     "CIFAR100_IF{IF}_mgda_maxiter1_1e-5eps"),

    # MGDA, eps=0.1, 10 iters, floor 1e-6, warmup_multistep (160,180)
    (f"{C100}/IF{{IF}}/mgda/seed1/config.yaml",
     {50: [123, 999], 100: list(ALL_SEEDS)},
     {"mgda_epsilon": 0.1, "mgda_max_iters": 10, "mgda_min_eigenvalue_eps": 1e-6}, None),

    # MGDA, eps=0.1, 10 iters, floor 1e-6, warmup20_cosine
    (f"{C100}/IF{{IF}}/mgda/seed1/config.yaml",
     {50: list(ALL_SEEDS), 100: list(ALL_SEEDS)},
     {"mgda_epsilon": 0.1, "mgda_max_iters": 10, "mgda_min_eigenvalue_eps": 1e-6,
      "scheduler": "warmup20_cosine"},
     "CIFAR100_IF{IF}_mgda_maxiter10_0.1eps_cosine"),

    # MGDA, eps=1e-5, 250 iters, floor 1e-6, warmup20_cosine
    (f"{C100}/IF200/mgda_cosine/seed1/config.yaml",
     {50: list(ALL_SEEDS), 100: list(ALL_SEEDS)},
     {"mgda_min_eigenvalue_eps": 1e-6}, None),

    # MGDA, eps=1e-5, 250 iters, floor 1e-6, warmup_multistep (gamma 0.5 at 100..180)
    (f"{C100}/IF200/mgda_multistep/seed1/config.yaml",
     {50: list(ALL_SEEDS), 100: list(ALL_SEEDS)},
     {"mgda_min_eigenvalue_eps": 1e-6}, None),

    # MGDA-LN / GN / LGN, eps=1e-5, 250 iters
    (f"{C100}/IF200/mgda_ln/seed1/config.yaml",  {200: list(ALL_SEEDS)}, {}, None),
    (f"{C100}/IF200/mgda_gn/seed1/config.yaml",  {200: list(ALL_SEEDS)}, {}, None),
    (f"{C100}/IF200/mgda_lgn/seed1/config.yaml", {200: list(ALL_SEEDS)}, {}, None),

    # MGDA-stable, eps=0.01, 2 iters, no logged floor -> the code at the time
    # (2026-02-10) hard-coded min_eigenvalue_eps=1e-10
    (f"{C100}/IF{{IF}}/mgda_stable/seed1/config.yaml",
     {50: list(ALL_SEEDS), 100: list(ALL_SEEDS)},
     {"mgda_epsilon": 0.01, "mgda_max_iters": 2, "mgda_min_eigenvalue_eps": 1e-10}, None),

    # MGDA-stable, eps=0.01, 2 iters, floor 1e-6
    (f"{C100}/IF{{IF}}/mgda_stable/seed1/config.yaml",
     {50: list(ALL_SEEDS), 100: list(ALL_SEEDS), 200: [1]},
     {"mgda_epsilon": 0.01, "mgda_max_iters": 2, "mgda_min_eigenvalue_eps": 1e-6},
     "CIFAR100_IF{IF}_mgda_stable_2iters_1e-2eps_1e-6min_eigenvalue_eps"),

    # MGDA-stable, eps=1e-5, 250 iters, floor 1e-3
    (f"{C100}/IF200/mgda_stable/seed1/config.yaml",
     {50: list(ALL_SEEDS), 100: list(ALL_SEEDS), 200: [123, 999]},
     {"mgda_epsilon": 1e-5, "mgda_max_iters": 250, "mgda_min_eigenvalue_eps": 1e-3}, None),

    # MGDA-stable, eps=1e-5, 250 iters, floor 1
    (f"{C100}/IF200/mgda_stable_1cutoff/seed1/config.yaml",
     {50: list(ALL_SEEDS), 100: list(ALL_SEEDS)}, {}, None),

    # CoMFort-stable, warmup20_cosine / warmup_multistep (gamma 0.5 at 100..180)
    (f"{C100}/IF200/comfort_stable_cosine/seed1/config.yaml",
     {50: list(ALL_SEEDS), 100: list(ALL_SEEDS)}, {}, None),
    (f"{C100}/IF200/comfort_stable_multistep5/seed1/config.yaml",
     {50: list(ALL_SEEDS), 100: list(ALL_SEEDS)}, {}, None),
]

# Repeat runs: settings that, under the current train.py, match runs that already
# exist under another label in the tracker. They run after PLAN, each label in its
# own wandb group so they never mix with the existing seeds.
#   "logged defaults" = runs whose wandb config carries no solver args; the current
#   train.py defaults are eps=1e-5, 250 iters, floor 1e-6.
DEFAULTS = {"mgda_epsilon": 1e-5, "mgda_max_iters": 250, "mgda_min_eigenvalue_eps": 1e-6}
SOLVER_SUFFIX = "250iters_1e-5eps_1e-6min_eigenvalue_eps"

REPEATS = [
    # ------------------------------------------------------------------ CIFAR-10-LT
    # MGDA, logged solver defaults
    (f"{C10}/IF50/mgda/seed1/config.yaml",
     {50: [123, 999], 100: [999], 200: list(ALL_SEEDS)},
     DEFAULTS, "CIFAR10_IF{IF}_mgda_logged_defaults"),
    # MGDA, eps=1e-5, 250 iters, floor 1e-6 (IF100 seed 999 is in PLAN, same group)
    (f"{C10}/IF50/mgda/seed1/config.yaml", {100: [1, 123]},
     DEFAULTS, "CIFAR10_IF{IF}_mgda_maxiter250_1e-5eps"),
    # MGDA-LN / GN / LGN, logged solver defaults
    (f"{C10}/IF50/mgda_ln/seed1/config.yaml",
     {50: [123, 999], 100: [123, 999], 200: list(ALL_SEEDS)},
     DEFAULTS, "CIFAR10_IF{IF}_mgda_ln_logged_defaults"),
    (f"{C10}/IF50/mgda_gn/seed1/config.yaml",
     {50: [123, 999], 100: [123, 999], 200: list(ALL_SEEDS)},
     DEFAULTS, "CIFAR10_IF{IF}_mgda_gn_logged_defaults"),
    (f"{C10}/IF50/mgda_lgn/seed1/config.yaml",
     {50: [123, 999], 100: [123, 999], 200: list(ALL_SEEDS)},
     DEFAULTS, "CIFAR10_IF{IF}_mgda_lgn_logged_defaults"),

    # ----------------------------------------------------------------- CIFAR-100-LT
    # Mean / UPGrad / AMTL / AMTL-Median, eps=1e-5, 250 iters, floor 1e-6
    *[
        (f"{C100}/IF{{IF}}/{agg}/seed1/config.yaml",
         {50: [123, 999], 100: list(ALL_SEEDS), 200: list(ALL_SEEDS)},
         DEFAULTS, f"CIFAR100_IF{{IF}}_{agg}_{SOLVER_SUFFIX}")
        for agg in ("mean", "upgrad", "amtl", "amtl_median")
    ],
    # AMTL-RMSE, logged solver defaults
    (f"{C100}/IF200/amtl_rmse/seed1/config.yaml", {200: list(ALL_SEEDS)},
     DEFAULTS, "CIFAR100_IF{IF}_amtl_rmse_logged_defaults"),
    # AMTL-RMSE, eps=1e-5, 250 iters, floor 1e-6
    (f"{C100}/IF{{IF}}/amtl_rmse/seed1/config.yaml",
     {50: list(ALL_SEEDS), 100: list(ALL_SEEDS)},
     DEFAULTS, f"CIFAR100_IF{{IF}}_amtl_rmse_{SOLVER_SUFFIX}"),
]


def expand_plan(include_repeats=True):
    """Turn PLAN (+ REPEATS) into a flat, ordered list of fully resolved run configs."""
    runs = []
    for base_tmpl, if_seeds, overrides, group_tmpl in PLAN + (REPEATS if include_repeats else []):
        for imb, seeds in if_seeds.items():
            for seed in seeds:
                base_path = os.path.join(ROOT, base_tmpl.format(IF=imb))
                cfg = parse_yaml_config(base_path)
                base_if = cfg["imb_factor"]
                cfg.update(overrides)
                cfg["imb_factor"] = imb
                cfg["seed"] = seed
                if group_tmpl:
                    group = group_tmpl.format(IF=imb)
                else:
                    group = cfg["wandb_group"].replace(f"_IF{base_if}_", f"_IF{imb}_")
                cfg["wandb_group"] = group
                cfg["wandb_name"] = f"{group}_seed{seed}"
                cfg["save_dir"] = os.path.join("checkpoints", "missing_runs", cfg["wandb_name"])
                runs.append((cfg["wandb_name"], base_path, cfg))

    names = [name for name, _, _ in runs]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        sys.exit(f"Duplicate run names in plan: {sorted(dupes)}")
    return runs


def load_done():
    if not os.path.exists(DONE_FILE):
        return set()
    with open(DONE_FILE) as f:
        return {line.split("\t")[0].strip() for line in f if line.strip()}


def mark_done(name, seconds):
    os.makedirs(os.path.dirname(DONE_FILE), exist_ok=True)
    with open(DONE_FILE, "a") as f:
        f.write(f"{name}\t{datetime.now():%Y-%m-%d %H:%M}\t{seconds / 3600:.2f}h\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="Print the run plan and exit")
    p.add_argument("--dry_run", action="store_true", help="Print commands without running")
    p.add_argument("--gpu_id", type=int, default=None, help="GPU for all runs (-1 for CPU)")
    p.add_argument("--num_workers", type=int, default=None, help="Dataloader workers for all runs")
    p.add_argument("--only", type=str, default=None, help="Only runs whose name contains this text")
    p.add_argument("--start", type=int, default=1, help="1-based index in the plan to start from")
    p.add_argument("--stop_on_error", action="store_true", help="Stop at the first failed run")
    p.add_argument("--rerun_done", action="store_true", help="Ignore logs/missing_runs_done.txt")
    p.add_argument("--skip_repeats", action="store_true",
                   help="Leave out REPEATS (runs that only repeat a setting under another label)")
    args = p.parse_args()

    runs = expand_plan(include_repeats=not args.skip_repeats)
    done = set() if args.rerun_done else load_done()

    if args.list:
        for i, (name, base, _) in enumerate(runs, 1):
            mark = "done" if name in done else "    "
            print(f"{i:3d} [{mark}] {name}   <- {os.path.relpath(base, ROOT)}")
        print(f"\n{len(runs)} runs in plan, {sum(n in done for n, _, _ in runs)} already done")
        return

    selected = [
        (i, r) for i, r in enumerate(runs, 1)
        if i >= args.start and (args.only is None or args.only in r[0])
    ]
    print(f"{len(runs)} runs in plan, {len(selected)} selected")

    results = []
    for i, (name, base, cfg) in selected:
        if name in done:
            print(f"[{i}/{len(runs)}] SKIP (done) {name}")
            continue
        if args.gpu_id is not None:
            cfg["gpu_id"] = args.gpu_id
        if args.num_workers is not None:
            cfg["num_workers"] = args.num_workers

        cmd = build_command(cfg, os.path.join(ROOT, "train.py"))
        print(f"\n{'=' * 80}\n[{i}/{len(runs)}] {name}\n  base: {os.path.relpath(base, ROOT)}")
        print(f"  cmd:  {' '.join(cmd)}\n{'=' * 80}", flush=True)
        if args.dry_run:
            continue

        os.makedirs(os.path.join(ROOT, cfg["save_dir"]), exist_ok=True)
        t0 = time.time()
        try:
            rc = subprocess.run(cmd, cwd=ROOT).returncode
        except KeyboardInterrupt:
            print(f"\n[INTERRUPTED] {name}")
            rc = 130
        results.append((name, rc))
        if rc == 0:
            mark_done(name, time.time() - t0)
            print(f"[SUCCESS] {name}")
        else:
            print(f"[FAILED rc={rc}] {name}")
            if rc == 130 or args.stop_on_error:
                break

    if results:
        print(f"\n{'=' * 80}\nSUMMARY\n{'=' * 80}")
        for name, rc in results:
            print(f"{'[SUCCESS]' if rc == 0 else '[FAILED] '} {name}")
        ok = sum(rc == 0 for _, rc in results)
        print(f"\n{ok}/{len(results)} succeeded")
        if ok < len(results):
            sys.exit(1)


if __name__ == "__main__":
    main()
