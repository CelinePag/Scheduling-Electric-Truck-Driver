"""The rolling-horizon look-ahead policy (LA).

At every stop, each candidate action is fixed and the window model is solved
over the next `horizon_h` hours of driving for each of `n_scenarios`
travel-time scenarios; the action with the lowest mean objective is executed.
Its durations come from a final solve at nominal travel times, with the
charge sized for the median consumption up to the next charger.  The tail of
the window is a MIP (base case) or its LP relaxation (tail="lp").

Decisions are appended to <instance>.partial.jsonl so that a stopped run
resumes where it was.
"""
from __future__ import annotations

import json
import os
import time
import zlib

import numpy as np

from .milp import INFEASIBLE_PENALTY as PEN, solve_horizon
from .rules import enumerate_actions, find_horizon_end_stop
from .settings import draw_scenarios
from .vehicle import Vehicle

CONFIG = dict(n_scenarios=25, horizon_h=24.0, tail="mip", time_limit=300, tiebreak_min=5.0,
              energy_quantile=0.5)


def label(cfg) -> str:
    """Run label of a configuration: "la" for the base case, e.g. "la_S10H24_lp"."""
    tag = "" if (cfg["n_scenarios"], cfg["horizon_h"]) == (25, 24.0) else \
        f"_S{cfg['n_scenarios']}H{cfg['horizon_h']:g}"
    return "la" + tag + ("_lp" if cfg["tail"] == "lp" else "")


def _prune(actions, stop, state, fd, horizon_h):
    """No b15 during a split, no charge-only on a full battery and, on a
    horizon of two days or less with reduced rests left, no regular rest."""
    out = []
    for a in actions:
        y, brk, rst = a["y"], a["break_type"], a["rest_type"]
        if brk == "b15" and state.phi == 1:
            continue
        if y and stop in fd["_K"] and state.e_arr > fd["Ecap"] - 1.0 and not brk and not rst:
            continue
        if horizon_h <= 48 and rst == "r1" and state.rho2_used < 2:
            continue
        out.append(a)
    return out or actions


def _solve_one(args):
    return solve_horizon(*args)


def select(fd, stop, veh, pool, cfg, prev_sol, cv, seed):
    """Score every action at `stop`.  Returns the action, its plan, the
    nominal plan of the window (the warm start of the next stop) and the
    (action, mean objective) of every candidate."""
    acts = _prune(enumerate_actions(stop, veh, fd), stop, veh, fd, cfg["horizon_h"])
    end, _ = find_horizon_end_stop(fd, stop, cfg["horizon_h"], veh)
    sseed = None if seed is None else zlib.crc32(f"{fd['title']}|{seed}|{stop}".encode())
    scen = draw_scenarios(fd, stop, end, cfg["n_scenarios"], cv, sseed)
    init = veh.as_init_state()
    rho2_left = int(fd["rho_bar"]) - veh.rho2_used
    ext_left = int(fd["ext_bar"]) - veh.ext_shift_used
    tl, tail = cfg["time_limit"], cfg["tail"]

    free = None                         # nominal plan without a fixed action, a warm start
    if prev_sol is not None:
        warm = [dict(s, i=s["i"] - 1) for s in prev_sol[1:] if s["i"] - 1 >= 0] or None
        r = solve_horizon(fd, stop, end, init, None, None, None, rho2_left, ext_left,
                          max(tl, 15), warm, tail)
        free = r["sol"] if r["feasible"] else None

    scored = []
    for a in acts:
        jobs = [(fd, stop, end, init, a, s["D"], s["E"], rho2_left, ext_left, tl, free, tail)
                for s in scen]
        res = []
        for f in [pool.submit(_solve_one, j) for j in jobs]:
            try:
                res.append(f.result())
            except Exception:
                res.append(dict(feasible=False, obj=PEN, sol=[]))
        objs = [r["obj"] for r in res]
        ok = [o for o in objs if o < PEN / 2]
        scored.append(dict(a=a, score=float(np.mean(objs)) if ok else PEN,
                           first=next((r for r in res if r["feasible"]), None)))
    scores = [(s["a"], s["score"]) for s in scored]
    if all(s["score"] >= PEN / 2 for s in scored):
        return None, None, None, scores

    # within 5 minutes, prefer charging during a break or rest
    tb = cfg["tiebreak_min"] / 60.0
    win = min(scored, key=lambda s: s["score"])
    if win["a"]["y"] == 0 and (win["a"]["break_type"] or win["a"]["rest_type"]):
        peers = [s for s in scored if s["a"]["y"] == 1 and s["score"] < PEN / 2
                 and s["a"]["break_type"] == win["a"]["break_type"]
                 and s["a"]["rest_type"] == win["a"]["rest_type"]]
        if peers and min(peers, key=lambda s: s["score"])["score"] <= win["score"] + tb:
            win = min(peers, key=lambda s: s["score"])
    if win["a"]["y"] == 1 and not win["a"]["break_type"]:
        peers = [s for s in scored
                 if s["a"]["y"] == 1 and s["a"]["break_type"] and s["score"] < PEN / 2]
        if peers and min(peers, key=lambda s: s["score"])["score"] <= win["score"] + tb:
            win = min(peers, key=lambda s: s["score"])
    best = dict(win["a"])

    if not (best["y"] or best["break_type"] or best["rest_type"]):
        nominal = dict(feasible=True, sol=[dict(i=0, tauc=0.0, tauq=0.0, taub=0.0, taur=0.0, y=0,
                                                b45=0, b15=0, b30=0, rho1=0, rho2=0, sigma=0)])
    else:
        nom = (fd, stop, end, init, best, None, None, rho2_left, ext_left, tl * 4, free)
        nominal = solve_horizon(*nom)
        if tail == "lp" and not nominal["feasible"]:
            # without the action fixed, then the first feasible scenario plan
            nominal = solve_horizon(fd, stop, end, init, None, *nom[5:])
            if not nominal["feasible"] and win["first"] is not None:
                nominal = win["first"]
        s0 = nominal["sol"][0] if nominal["feasible"] and nominal["sol"] else None
        # a charge long enough to hold a break counts as one
        if (s0 is not None and stop in fd["_K"] and best["y"] == 1
                and best["break_type"] in (None, "b15", "b30") and not best["rest_type"]
                and s0["sigma"] == 0):
            if s0["tauc"] >= fd["Tb45"] - 1e-6:
                s0["b45"], best["break_type"] = 1, "b45"
            elif s0["tauc"] >= fd["Tb30"] - 1e-6 and best["break_type"] in (None, "b15"):
                s0["b30"], best["break_type"] = 1, "b30"
    sol = nominal["sol"] if nominal["feasible"] and nominal["sol"] else None
    return best, (sol[0] if sol else None), sol, scores


def run(fd, D_real, E_real, cv, pool, partial, seed=0, cfg=CONFIG):
    """Drive one route with the LA on its realization; returns the vehicle and
    the decision times.  Resumes from the decisions in `partial`."""
    fd = dict(fd, la_energy_quantile=cfg["energy_quantile"], la_energy_cv=cv)
    warm_path = partial + ".warm"
    veh = Vehicle(fd)
    veh.advance(dict(y=0, break_type=None, rest_type=None), D_real[0], E_real[0], None)
    done = []
    if os.path.exists(partial):
        with open(partial) as fh:
            done = [json.loads(line) for line in fh if line.strip()]
    for r in done:
        veh.advance(r["action"], D_real[r["stop"]], E_real[r["stop"]], r["plan"])
    prev = None
    if done and os.path.exists(warm_path):
        with open(warm_path) as fh:
            prev = json.load(fh)
    decisions = [dict(stop=r["stop"], seconds=r["seconds"]) for r in done]
    with open(partial, "a") as out:
        while not veh.is_halted and veh.stop < fd["N"]:
            stop, t0 = veh.stop, time.perf_counter()
            action, plan, prev, _ = select(fd, stop, veh, pool, cfg, prev, cv, seed)
            if action is None:
                veh.halted_at, veh.halt_reason = stop, "no_feasible_action"
                break
            rec = dict(stop=stop, action=action, plan=plan, seconds=time.perf_counter() - t0)
            decisions.append(dict(stop=stop, seconds=rec["seconds"]))
            veh.advance(action, D_real[stop], E_real[stop], plan)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            with open(warm_path, "w") as fh:
                json.dump(prev, fh)
    for p in (partial, warm_path):
        if os.path.exists(p):
            os.remove(p)
    return veh, decisions
