"""Routes: generation, variants and loading.

A route is a corridor with a charging station about every 60 km, customers in
three clusters and rest areas every 25 km on long legs.  Each instance file
holds the route data ("instance") and one realization of the travel times and
energies of its legs (D_real, E_real), on which every method is evaluated.

    python -m src.instances base     # 900 routes: 3 lengths x 3 customer counts x 4 windows x 25
    python -m src.instances oat      # one-at-a-time variants of 300 of them
    python -m src.instances grid     # battery x charger power grid on 200 of them
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random

import numpy as np

from . import paths
from .settings import (BATTERY_CAPACITY, BETA_TW, CHARGER_POWER_BASE_KW, CS_SPACING_KM,
                       CUST_CLASSES, CUST_TAG, CUSTOMERS_PER_CLASS, DISTANCES_CLASS, EBAR_FRACS,
                       EXT_BAR, LAYBY_MIN_LEG_H, LAYBY_SPACING_KM, M_LAYBY_H, M_MAN_DEFAULT_H,
                       M_SEQ_H, M_STOP_H, QUEUE_WAIT_MEAN_MIN, QUEUE_WAIT_STD_MIN, RHO_BAR,
                       ROUTE_CLASSES, ROUTE_TAG, SERVICE_TIME_H, SOC_MIN_FRAC, T_SPR1, T_SPR2,
                       T_START, TRAVEL_TIME_CV, TWK_DRV, V_NOM, WINDOW_CLASSES,
                       WINDOW_HALF_WIDTH, WINDOW_TAG, XI_MAX, XI_MIN, Tb15, Tb30, Tb45,
                       Tdrv_cons, Tdrv_sh1, Tdrv_sh2, Tr1, Tr2, Twrk_cons2, charging_curve, ecr,
                       sample_multipliers)

# one-at-a-time variants: tag -> generator argument
OAT_AXES = {"cs30": ("cs_spacing_km", 30), "cs100": ("cs_spacing_km", 100),
            "kw150": ("charger_power_kw", 150), "kw700": ("charger_power_kw", 700),
            "kw1000": ("charger_power_kw", 1000), "kwh300": ("battery_kwh", 300),
            "kwh700": ("battery_kwh", 700), "kwh900": ("battery_kwh", 900)}
GRID_KWH, GRID_KW = (300, 700, 900), (150, 700, 1000)
# the routes of the additional experiments (variants, diesel)
OAT_SCOPE = dict(routes=ROUTE_CLASSES, customers=("few", "many"), windows=("none", "tight"))
GRID_SCOPE = dict(routes=("short", "medium"), customers=("few", "many"), windows=("none", "tight"))


def compute_time_bounds(I, C, K, D, S, Q, Tbar, T_hor, t0=0.0, Man_default=M_MAN_DEFAULT_H):
    """Earliest and latest arrival time at every stop (bounds for the MILP)."""
    TK = Tbar[max(Tbar)]
    C, K = set(C), set(K)
    lb, ub = {0: t0}, {0: t0}
    for i in range(max(I)):
        if i in C:
            dmin = S.get(i, 0.0)
            dmax = dmin + Tb45 + Tr1 + Man_default + 0.1
        elif i in K:
            dmin, dmax = 0.0, Q.get(i, 0.0) + TK + Tb45 + Tr1 + Man_default + 0.1
        else:
            dmin = dmax = 0.0
        lb[i + 1] = lb[i] + dmin + D.get(i, 0.0)
        ub[i + 1] = min(T_hor, ub[i] + dmax + D.get(i, 0.0))
    return lb, ub


def compute_horizon_bigM(N, D, S, Q, M_stop, Tr1_h, pad=XI_MAX - 1.0):
    """An upper bound on any route duration (big-M of the window constraints)."""
    return (sum(D.get(i, 0.0) for i in range(N)) * (1.0 + pad)
            + sum(S.values()) + sum(Q.values()) + sum(M_stop.values()) + (N + 1) * Tr1_h)


def _queue(rng):
    mean, sd = QUEUE_WAIT_MEAN_MIN, QUEUE_WAIT_STD_MIN
    mu = np.log(mean ** 2 / np.sqrt(sd ** 2 + mean ** 2))
    sigma = np.sqrt(np.log(1 + (sd / mean) ** 2))
    return mu, sigma


def make_data(I, C, K, L, D, E, km, Bcap, rng, charger_power_kw=None) -> dict:
    """The route data dict used by every model."""
    N = max(I)
    assert set(C) | set(K) | set(L) == set(I) - {0, N}
    # a route must fit between two weekly rests
    assert sum(D.get(i, 0.0) for i in range(N)) <= TWK_DRV + 1e-9, "weekly driving exceeded"
    mu, sigma = _queue(rng)
    Q = {i: rng.lognormal(mu, sigma) / 60 for i in K}
    M_stop, M_seq = {i: M_STOP_H for i in K}, {i: M_SEQ_H for i in K}
    S = {c: SERVICE_TIME_H for c in C}
    Tbar = charging_curve(charger_power_kw or CHARGER_POWER_BASE_KW, Bcap)
    T_hor = T_START + 7 * 24
    lb_t, ub_t = compute_time_bounds(I, C, K, D, S, Q, Tbar, T_hor, t0=T_START)
    return prepare(dict(
        N=N, I=I, C=C, K=K, L=L, R=sorted(EBAR_FRACS), Rseg=sorted(EBAR_FRACS)[1:],
        Q=Q, M={i: M_MAN_DEFAULT_H for i in range(N + 1)}, M_stop=M_stop, M_seq=M_seq,
        M_lay={i: M_LAYBY_H for i in L}, D=D, E=E, km=km, S=S,
        E0=Bcap, Ecap=Bcap, Emin=SOC_MIN_FRAC * Bcap,
        Ebar={r: EBAR_FRACS[r] * Bcap for r in EBAR_FRACS}, Tbar=Tbar,
        Wha={c: T_START for c in C}, Whf={c: T_START + 2e7 for c in C},
        H=compute_horizon_bigM(N, D, S, Q, M_stop, Tr1), beta=BETA_TW,
        T_hor=T_hor, T_START=T_START, lb_t=lb_t, ub_t=ub_t,
        Tb45=Tb45, Tb15=Tb15, Tb30=Tb30, Tr1=Tr1, Tr2=Tr2, Tdrv_cons=Tdrv_cons,
        Tdrv_sh1=Tdrv_sh1, Tdrv_sh2=Tdrv_sh2, Twrk_cons2=Twrk_cons2, Tspr1=T_SPR1,
        Tspr2=T_SPR2, rho_bar=RHO_BAR, ext_bar=EXT_BAR,
        M_drv=Tdrv_cons, M_sd=Tdrv_sh2, M_sw=T_SPR2, M_h=T_SPR2))


def insert_laybys(I, C, K, D, km):
    """Split every leg longer than LAYBY_MIN_LEG_H into ~25 km pieces separated
    by rest areas; returns the re-indexed (I, C, K, L, D, E, km)."""
    C_set, K_set = set(C), set(K)
    C2, K2, L2, D2, E2, km2 = [], [], [], {}, {}, {}
    idx = 0
    for i in range(max(I)):
        if i in C_set:
            C2.append(idx)
        elif i in K_set:
            K2.append(idx)
        leg_km, leg_h = km.get(i, D.get(i, 0.0) * V_NOM), D.get(i, 0.0)
        v = leg_km / leg_h if leg_h > 1e-9 else V_NOM
        if leg_h > LAYBY_MIN_LEG_H and leg_km > LAYBY_SPACING_KM:
            n = max(1, int(math.ceil(leg_km / LAYBY_SPACING_KM)) - 1)
            seg = leg_km / (n + 1)
            for j in range(n + 1):
                D2[idx], km2[idx], E2[idx] = seg / v, seg, seg * ecr(v)
                idx += 1
                if j < n:
                    L2.append(idx)
        else:
            D2[idx], km2[idx], E2[idx] = leg_h, leg_km, leg_km * ecr(v)
            idx += 1
    return list(range(idx + 1)), C2, K2, L2, D2, E2, km2


def random_route(route_class, customers_class, rnd, rng, cs_spacing_km=None,
                 charger_power_kw=None, battery_kwh=None) -> dict:
    """Corridor geometry from `rnd` (random.Random) and queues from `rng`."""
    spacing = int(cs_spacing_km) if cs_spacing_km else CS_SPACING_KM
    n_cust = rnd.randint(*CUSTOMERS_PER_CLASS[customers_class])
    length = rnd.randint(*DISTANCES_CLASS[route_class])
    centers = [rnd.randint(int(0.25 * length), int(0.30 * length)),
               rnd.randint(int(0.50 * length), int(0.55 * length)),
               rnd.randint(int(0.70 * length), int(0.75 * length))]
    cust = sorted(rnd.choice(centers) + rnd.randint(-75, 75) + 0.5 for _ in range(n_cust))
    I, C, K = [0], [], []
    D = {0: spacing / V_NOM}
    E = {0: spacing * ecr(V_NOM)}
    n, c, prev_cs = 1, 0, 0
    for dist in range(spacing, length, spacing):
        real = dist + rnd.randint(-19, 19)
        prev = prev_cs
        while c < len(cust) and prev_cs < cust[c] < real:
            I.append(n)
            C.append(n)
            D[n], E[n] = (cust[c] - prev) / V_NOM, (cust[c] - prev) * ecr(V_NOM)
            n, prev, c = n + 1, cust[c], c + 1
        I.append(n)
        K.append(n)
        D[n], E[n] = (real - prev) / V_NOM, (real - prev) * ecr(V_NOM)
        n, prev_cs = n + 1, real
    I.append(n)
    km = {i: V_NOM * D[i] for i in D}
    I, C, K, L, D, E, km = insert_laybys(I, C, K, D, km)
    return make_data(I, C, K, L, D, E, km, float(battery_kwh) if battery_kwh else BATTERY_CAPACITY,
                     rng, charger_power_kw)


def _nominal_arrivals(fd, time_limit=120, mip_gap=0.05):
    """Arrival times of the deterministic schedule (MILP, nominal travel times)."""
    import pyomo.environ as pyo
    from .milp import build_model, solve
    try:
        m = build_model(fd)
        status, _ = solve(m, time_limit, mip_gap)
        if status in ("optimal", "feasible", "maxTimeLimit"):
            obj = pyo.value(m.obj)
            if obj is not None and obj < 1e8:
                return [float(pyo.value(m.ta[i])) for i in fd["I"]]
    except Exception:
        pass
    from .greedy import nominal_arrivals
    return nominal_arrivals(fd)


def name_of(route_class, customers_class, window_class, seed):
    return f"{ROUTE_TAG[route_class]}{CUST_TAG[customers_class]}{WINDOW_TAG[window_class]}_{seed}"


def generate(route_class, customers_class, window_class, seed, cv=TRAVEL_TIME_CV,
             **variant) -> dict:
    """One instance payload.  Everything is drawn from one seed derived from
    the class and the seed, so a variant (charger power, battery, spacing) of a
    route keeps its customers, queues and travel-time draw."""
    for attempt in range(5):
        key = f"{route_class}|{customers_class}|{window_class}|{seed}|{attempt}"
        geo_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")
        rnd, rng = random.Random(geo_seed), np.random.default_rng(geo_seed)
        try:
            fd = random_route(route_class, customers_class, rnd, rng, **variant)
            break
        except AssertionError:
            continue
    else:
        raise RuntimeError("no feasible route for "
                           + name_of(route_class, customers_class, window_class, seed))
    N = fd["N"]
    xi = sample_multipliers(N, rng, cv=cv)
    D_real, E_real = [], []
    for leg in range(N):
        d = fd["D"].get(leg, 0.0) * float(xi[leg])
        L = fd["km"].get(leg, fd["D"].get(leg, 0.0) * V_NOM)
        D_real.append(round(d, 6))
        E_real.append(round(L * ecr(L / d if d > 0 else V_NOM), 4))
    if window_class != "none":
        # windows centred on the deterministic schedule, each its own width
        t_nom = _nominal_arrivals(fd)
        lo, hi = WINDOW_HALF_WIDTH[window_class]
        for c in sorted(fd["C"]):
            hw = float(rng.uniform(lo, hi))
            jit = float(rng.uniform(-0.1, 0.1)) * hw
            fd["Wha"][c] = max(T_START, t_nom[c] + jit - hw)
            fd["Whf"][c] = t_nom[c] + jit + hw
    fd["title"] = name_of(route_class, customers_class, window_class, seed)
    meta = dict(route_class=route_class, customers_class=customers_class,
                window_class=window_class, seed=seed, geometry_seed=geo_seed, cv=cv,
                xi_min=XI_MIN, xi_max=XI_MAX, **variant)
    inst = _json_safe({k: v for k, v in fd.items() if not k.startswith("_")})
    return dict(meta=meta, instance=inst, D_real=D_real, E_real=E_real)


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def _int_keys(obj):
    if isinstance(obj, dict):
        return {(int(k) if isinstance(k, str) and k.lstrip("-").isdigit() else k): _int_keys(v)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_int_keys(v) for v in obj]
    return obj


def prepare(fd: dict) -> dict:
    """Add the stop-type sets the simulator and the models look up."""
    fd.setdefault("L", [])
    fd.setdefault("M_lay", {})
    fd["_K"], fd["_C"], fd["_L"] = set(fd["K"]), set(fd["C"]), set(fd["L"])
    return fd


def diesel(fd: dict, E_real: list) -> tuple[dict, list]:
    """The same route driven by a diesel truck: no energy use, no charger
    queue, no move off the charging bay.  The stop manoeuvre stays: a diesel
    pulls off for a break as well."""
    fd = dict(fd)
    fd["E"] = {i: 0.0 for i in range(fd["N"])}
    fd["E0"] = fd["Ecap"]
    fd["Q"] = {k: 0.0 for k in fd["K"]}
    fd["M_seq"] = {k: 0.0 for k in fd["K"]}
    fd["no_charging"] = True
    return fd, [0.0] * len(E_real)


def load(path: str, as_diesel: bool = False):
    """(route data, D_real, E_real, cv) of an instance file."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    fd = prepare(_int_keys(data["instance"]))
    fd["title"] = os.path.splitext(os.path.basename(path))[0]
    D_real, E_real = data["D_real"], data["E_real"]
    if as_diesel:
        fd, E_real = diesel(fd, E_real)
    return fd, D_real, E_real, data["meta"].get("cv", TRAVEL_TIME_CV)


def _write(payload, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)


def _classes(scope):
    for rc in scope["routes"]:
        for cc in scope["customers"]:
            for wc in scope["windows"]:
                yield rc, cc, wc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["base", "oat", "grid"])
    ap.add_argument("--seeds", default="1-25")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = range(lo, hi + 1)
    if a.what == "base":
        full = dict(routes=ROUTE_CLASSES, customers=CUST_CLASSES, windows=WINDOW_CLASSES)
        jobs = [("base", "", {}, full)]
    elif a.what == "oat":
        jobs = [(os.path.join("oat", tag), tag, {arg: v}, OAT_SCOPE)
                for tag, (arg, v) in OAT_AXES.items()]
    else:
        jobs = [(os.path.join("grid", f"kwh{b}_kw{p}"), f"kwh{b}_kw{p}",
                 dict(battery_kwh=b, charger_power_kw=p), GRID_SCOPE)
                for b in GRID_KWH for p in GRID_KW]
    for sub, tag, variant, scope in jobs:
        for rc, cc, wc in _classes(scope):
            for s in seeds:
                name = name_of(rc, cc, wc, s) + (f"__{tag}" if tag else "")
                out = os.path.join(paths.INSTANCES, sub, name + ".json")
                if os.path.exists(out):
                    continue
                p = generate(rc, cc, wc, s, **variant)
                p["instance"]["title"] = name
                _write(p, out)


if __name__ == "__main__":
    main()
