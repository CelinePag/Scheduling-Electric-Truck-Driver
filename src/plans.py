"""Schedules planned before departure.

RO   the box-robust plan: the full-route model with every leg at its slowest
     travel time (xi_max) for the time constraints and at its fastest speed
     (xi_min) for the energy, executed as is.
DET  the nominal plan: the same model at nominal travel times, executed as
     is, raw or behind the safeguard (checks at nominal travel times;
     an overridden stop is executed with minimum durations, charge to full).
2SP  the two-stage stochastic plan over 25 scenarios: its charges, breaks and
     rests are kept, the durations are re-optimized at every stop from the
     realized state over the rest of the route, and if that is infeasible a
     repair may add (never remove) activities.
"""
from __future__ import annotations

import json
import os
import time

from . import twosp
from .milp import solve_horizon
from .rules import supervise
from .settings import V_NOM, XI_MAX, XI_MIN, draw_scenarios, ecr
from .vehicle import Vehicle

NONE = dict(y=0, break_type=None, rest_type=None)


def box_scenario(fd: dict) -> dict:
    D, E = {}, {}
    for i in range(fd["N"]):
        d = fd["D"].get(i, 0.0)
        L = fd["km"].get(i, d * V_NOM)
        D[i] = d * XI_MAX
        E[i] = L * ecr(L / max(d * XI_MIN, 1e-9))
    return dict(D=D, E=E)


def nominal_scenario(fd: dict) -> dict:
    return dict(D={i: float(fd["D"].get(i, 0.0)) for i in range(fd["N"])},
                E={i: float(fd["E"].get(i, 0.0)) for i in range(fd["N"])})


def solve_plan(fd, scenarios, objective, share, time_limit, with_durations):
    t0 = time.perf_counter()
    m = twosp.build(fd, scenarios, objective, share)
    info = twosp.solve_model(m, time_limit)
    info["seconds"] = time.perf_counter() - t0
    info["plan"] = twosp.plan_of(m, fd, with_durations) if info["feasible"] else None
    return info


def _stop_plan(e: dict) -> dict:
    brk, rst = e.get("break_type"), e.get("rest_type")
    return dict(taub=e["taub"], tauc=e["tauc"], taur=e["taur"], tauq=e["tauq"],
                sigma=e["sigma"], y=int(e["y"]), b45=int(brk == "b45"), b15=int(brk == "b15"),
                b30=int(brk == "b30"), rho1=int(rst == "r1"), rho2=int(rst == "r2"))


def execute_static(fd, plan, D_real, E_real, cv, safeguard=False, q=None):
    """Drive the plan with its durations as they are."""
    veh = Vehicle(fd)
    by = {e["i"]: e for e in plan}
    ev = dict(interventions=[], stop_seconds=[])
    for stop in range(fd["N"]):
        t0 = time.perf_counter()
        action, sp = dict(NONE), None
        if stop > 0:
            e = by.get(stop, NONE)
            action = dict(y=int(e.get("y", 0)), break_type=e.get("break_type"),
                          rest_type=e.get("rest_type"))
            sp = _stop_plan(e) if "tauc" in e else None
            if safeguard:
                action, itv = supervise(fd, stop, veh, action, cv, q)
                if itv is not None:
                    ev["interventions"].append(itv)
                    sp = None
        ev["stop_seconds"].append(time.perf_counter() - t0)
        veh.advance(action, D_real[stop], E_real[stop], sp)
        if veh.is_halted:
            break
    return veh, ev


def execute_recourse(fd, plan, D_real, E_real, time_limit=60):
    """Drive the plan's activities, re-optimizing their durations at every stop."""
    N = fd["N"]
    veh = Vehicle(fd)
    by = {e["i"]: dict(y=int(e["y"]), break_type=e["break_type"], rest_type=e["rest_type"])
          for e in plan}
    ev = dict(repairs=[], plan_failures=[], stop_seconds=[])
    for stop in range(N):
        t0 = time.perf_counter()
        action, sp = dict(NONE), None
        if stop > 0:
            action = dict(by.get(stop, NONE))
            fixed = {j: by[stop + j] for j in range(N - stop) if stop + j in by}
            args = (fd, stop, N, veh.as_init_state(), None, None, None,
                    int(fd["rho_bar"]) - veh.rho2_used, int(fd["ext_bar"]) - veh.ext_shift_used,
                    time_limit, None, "mip", fixed)
            r = solve_horizon(*args, plan_mode="fix")
            if not r["feasible"]:
                r = solve_horizon(*args, plan_mode="repair")
                if r["feasible"]:
                    added = []
                    for s in r["sol"]:
                        g = stop + s["i"]
                        new = dict(y=int(s["y"]),
                                   break_type="b45" if s["b45"] else "b15" if s["b15"] else
                                   "b30" if s["b30"] else None,
                                   rest_type="r1" if s["rho1"] else "r2" if s["rho2"] else None)
                        old = by.get(g, NONE)
                        added += [f"{k}@{g}={new[k]}" for k in new if new[k] and not old.get(k)]
                        by[g] = new
                    ev["repairs"].append(dict(stop=stop, added=added))
                    action = dict(by.get(stop, NONE))
                else:
                    ev["plan_failures"].append(stop)
                    r = None
            sp = r["sol"][0] if r else None
        ev["stop_seconds"].append(time.perf_counter() - t0)
        veh.advance(action, D_real[stop], E_real[stop], sp)
        if veh.is_halted:
            break
    return veh, ev


def run_ro(fd, D_real, E_real, cv, time_limit=7200):
    info = solve_plan(fd, [box_scenario(fd)], "max", True, time_limit, True)
    if not info["feasible"]:
        return None, info
    veh, ev = execute_static(fd, info["plan"], D_real, E_real, cv)
    return veh, dict(info, **ev)


def run_det(fd, D_real, E_real, cv, safeguard=False, time_limit=7200, plan_file=None):
    """The raw and the safeguarded runs of an instance execute the same plan,
    solved once and kept in plan_file."""
    info = None
    if plan_file and os.path.exists(plan_file):
        with open(plan_file) as fh:
            info = json.load(fh)
    if info is None:
        info = solve_plan(fd, [nominal_scenario(fd)], "max", True, time_limit, True)
        if plan_file and info["feasible"]:
            os.makedirs(os.path.dirname(plan_file), exist_ok=True)
            with open(plan_file, "w") as fh:
                json.dump(info, fh)
    if not info["feasible"]:
        return None, info
    veh, ev = execute_static(fd, info["plan"], D_real, E_real, cv, safeguard=safeguard)
    return veh, dict(info, **ev)


def run_2sp(fd, D_real, E_real, cv, n_scenarios=25, seed=None, time_limit=7200):
    scen = draw_scenarios(fd, 0, fd["N"], n_scenarios, cv, seed)
    info = solve_plan(fd, scen, "mean", False, time_limit, False)
    if not info["feasible"]:
        return None, info
    veh, ev = execute_recourse(fd, info["plan"], D_real, E_real)
    return veh, dict(info, **ev)
