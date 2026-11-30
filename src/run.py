"""Run a method on a group of routes; one JSON file per route in
runs/<method>/<group>/.  Routes that already have a file are skipped.

    python -m src.run greedy base
    python -m src.run la base --workers 8                   # 25 scenarios, 24 h, MIP tail
    python -m src.run la base --scenarios 10 --tail lp      # a configuration of the LA
    python -m src.run ro base
    python -m src.run 2sp base
    python -m src.run det base [--safeguard]
    python -m src.run oracle base

Groups: base, diesel (the base routes driven by a diesel truck), a
one-at-a-time variant (kw150, ...) or a grid cell (kwh300_kw150, ...).
Filters: --routes short,medium --customers few,many --windows none,tight
--seeds 1-10; --slice i/n runs every n-th route starting at the i-th.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

from . import greedy, lookahead, oracle, paths, plans
from .instances import load


def result(fd, veh, method, group, info=None, decisions=None) -> dict:
    """Outcome, duration, missed windows, violations and the executed schedule."""
    N = fd["N"]
    done = (not veh.is_halted) and veh.stop >= N
    dur = veh.t_arr - fd["T_START"]
    miss = veh.tw_misses.values()
    out = dict(instance=fd["title"], group=group, method=method, completed=bool(done),
               halted_at=veh.halted_at, halt_reason=veh.halt_reason, n_stops=N,
               duration=dur if done else None, partial_duration=None if done else dur,
               customers=len(fd["C"]), misses=len(veh.tw_misses),
               early=sum(m["type"] == "early" for m in miss),
               late=sum(m["type"] == "late" for m in miss),
               violations=veh.violations,
               rests=sum(a["rest_type"] is not None for a in veh.actions),
               charges=sum(int(a["y"]) for a in veh.actions),
               decisions=decisions or [],
               schedule=dict(stop=veh.stop_history, t_arr=veh.t_arr_history,
                             e_arr=veh.e_arr_history, actions=veh.actions,
                             durations=veh.durations))
    if info is not None:
        out["offline"] = {k: info.get(k) for k in ("status", "obj", "bound", "gap", "seconds")}
        for k in ("repairs", "plan_failures", "interventions"):
            if k in info:
                out[k] = info[k]
    return out


def no_plan(fd, method, group, info) -> dict:
    return dict(instance=fd["title"], group=group, method=method, completed=False,
                halt_reason="no_plan", n_stops=fd["N"], duration=None,
                offline={k: info.get(k) for k in ("status", "obj", "bound", "gap", "seconds")})


def _seeds(spec):
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def _seed(fd, base):
    return None if base < 0 else zlib.crc32(f"{fd['title']}|{base}".encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["greedy", "la", "ro", "2sp", "det", "oracle"])
    ap.add_argument("group")
    ap.add_argument("--routes"), ap.add_argument("--customers"), ap.add_argument("--windows")
    ap.add_argument("--seeds", help="e.g. 1-10 or 1,3,5")
    ap.add_argument("--slice", default="0/1", help="i/n: this process's share of the routes")
    ap.add_argument("--scenarios", type=int, default=25, help="LA and 2SP")
    ap.add_argument("--horizon", type=float, default=24.0, help="LA look-ahead (h)")
    ap.add_argument("--tail", choices=["mip", "lp"], default="mip", help="LA window tail")
    ap.add_argument("--workers", type=int, default=8, help="LA parallel solves")
    ap.add_argument("--seed", type=int, default=0, help="scenario seed (-1: unseeded)")
    ap.add_argument("--time-limit", type=int, default=7200, help="RO, 2SP, DET, oracle (s)")
    ap.add_argument("--safeguard", action="store_true", help="DET behind the safeguard")
    a = ap.parse_args()

    split = lambda s: s.split(",") if s else None                     # noqa: E731
    files = paths.route_files(a.group, split(a.routes), split(a.customers), split(a.windows),
                              _seeds(a.seeds))
    i, n = (int(x) for x in a.slice.split("/"))
    files = files[i::n]
    cfg = dict(lookahead.CONFIG, n_scenarios=a.scenarios, horizon_h=a.horizon, tail=a.tail)
    label = {"la": lookahead.label(cfg), "det": "det_safe" if a.safeguard else "det"}.get(
        a.method, a.method)
    out_dir = paths.run_dir(label, a.group)
    os.makedirs(out_dir, exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=a.workers) if a.method == "la" else None
    try:
        for f in files:
            name = paths.name_of(f)
            out = os.path.join(out_dir, name + ".json")
            if os.path.exists(out):
                continue
            fd, D, E, cv = load(f, as_diesel=a.group == "diesel")
            t0 = time.perf_counter()
            if a.method == "oracle":
                r = oracle.solve_oracle(fd, D, E, cv, a.time_limit)
                r.update(instance=name, group=a.group, method="oracle")
            elif a.method == "greedy":
                veh = greedy.run(fd, D, E, cv)
                sec = (time.perf_counter() - t0) / max(1, len(veh.actions))
                r = result(fd, veh, "greedy", a.group,
                           decisions=[[s, sec] for s in veh.stop_history[:len(veh.actions)]])
            elif a.method == "la":
                veh, dec = lookahead.run(fd, D, E, cv, pool, out + ".partial", a.seed, cfg)
                r = result(fd, veh, label, a.group, decisions=[[d["stop"], d["seconds"]]
                                                               for d in dec])
                r["config"] = cfg
            else:
                if a.method == "ro":
                    veh, info = plans.run_ro(fd, D, E, cv, a.time_limit)
                elif a.method == "2sp":
                    veh, info = plans.run_2sp(fd, D, E, cv, a.scenarios, _seed(fd, a.seed),
                                              a.time_limit)
                else:
                    plan_file = os.path.join(paths.run_dir("det_plan", a.group), name + ".json")
                    veh, info = plans.run_det(fd, D, E, cv, a.safeguard, a.time_limit, plan_file)
                if veh is None:
                    r = no_plan(fd, label, a.group, info)
                else:
                    r = result(fd, veh, label, a.group, info,
                               [[k, s] for k, s in enumerate(info["stop_seconds"])])
            r["seconds"] = time.perf_counter() - t0
            with open(out, "w") as fh:
                json.dump(r, fh)
            print(f"{label} {name}: completed={r.get('completed', r.get('feasible'))} "
                  f"duration={r.get('duration')}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()


if __name__ == "__main__":
    main()
