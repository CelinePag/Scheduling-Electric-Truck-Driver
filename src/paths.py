"""Where inputs and outputs live (override the root with CAB_HOME).

Route groups:
    base               the 900 base routes
    diesel             the base routes driven by a diesel truck
    kwh300 ... cs100   one-at-a-time variants (instances/oat/<tag>)
    kwh300_kw150 ...   battery x charger power grid (instances/grid/<tag>)
"""
from __future__ import annotations

import glob
import os
import re

ROOT = os.environ.get("CAB_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INSTANCES = os.path.join(ROOT, "data", "instances")
RUNS = os.path.join(ROOT, "runs")
RESULTS = os.path.join(ROOT, "results")

_NAME = re.compile(r"^R(short|medium|long)C(few|medium|many)T(none|tight|medium|large)"
                   r"_(\d+)(?:__(.+))?$")


def name_of(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def parse(name: str) -> dict:
    """'RshortCfewTnone_12__kw150' -> route, customers, windows, seed, tag."""
    m = _NAME.match(name)
    if not m:
        raise ValueError(f"not an instance name: {name}")
    return dict(route=m[1], customers=m[2], windows=m[3], seed=int(m[4]), tag=m[5])


def instance_dir(group: str) -> str:
    if group in ("base", "diesel"):
        return os.path.join(INSTANCES, "base")
    if "_kw" in group:
        return os.path.join(INSTANCES, "grid", group)
    return os.path.join(INSTANCES, "oat", group)


def route_files(group: str, routes=None, customers=None, windows=None, seeds=None) -> list[str]:
    """Instance files of a group, optionally filtered by class and seed."""
    out = []
    for f in sorted(glob.glob(os.path.join(instance_dir(group), "*.json"))):
        p = parse(name_of(f))
        if ((routes and p["route"] not in routes) or (customers and p["customers"] not in customers)
                or (windows and p["windows"] not in windows) or (seeds and p["seed"] not in seeds)):
            continue
        out.append(f)
    return out


def run_dir(label: str, group: str) -> str:
    """runs/<method label>/<group>, e.g. runs/la_S10H24/base."""
    return os.path.join(RUNS, label, group)
