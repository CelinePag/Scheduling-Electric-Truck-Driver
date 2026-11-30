"""The figures of the paper (Figures 5-9) from the run files.  Each is written
to results/<name>.pdf and .png, with the plotted values in results/<name>.csv.

    python -m src.figures                 # every figure
    python -m src.figures fig5 fig8

    fig5  Figure 5  gap to the oracle: 2SP, Greedy, LA by route and customer class
    fig6  Figure 6  look-ahead configurations: decision time against gap
    fig7  Figure 7  one-at-a-time sensitivity of route duration
    fig8  Figure 8  battery capacity x charger power (Greedy)
    fig9  Figure 9  route duration against a diesel truck, by component

A paired comparison (Figures 7-9) uses an instance only when both runs exist,
both are feasible and, for LA, both use the same configuration.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import statistics
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import ticker  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

from . import paths  # noqa: E402
from .instances import GRID_KW, GRID_KWH, OAT_SCOPE, load  # noqa: E402
from .settings import (BATTERY_CAPACITY, BETA_TW, CHARGER_POWER_BASE_KW,  # noqa: E402
                       ROUTE_CLASSES, T_START)

COLOR = {"greedy": "#0072B2", "ro": "#D55E00", "la": "#009E73", "2sp": "#CC79A7",
         "oracle": "#3A3A3A"}
LABEL = {"greedy": "Greedy", "ro": "RO", "la": "LA", "2sp": "2SP", "oracle": "Oracle"}
ROUTE_LABEL = {"short": "Short route", "medium": "Medium route", "long": "Long route"}
INK, MUTED, GRID, BASELINE = "#000000", "#555555", "#e0e0e0", "#333333"
INFEAS = LinearSegmentedColormap.from_list("infeas", ["#009E73", "#F0E442", "#D55E00"])
RC = {"font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.titlesize": 8.5,
      "axes.labelsize": 8, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.5,
      "ytick.labelsize": 7.5, "figure.dpi": 150, "savefig.bbox": "tight"}
_RUNS, _INST = {}, {}


# -- run files -------------------------------------------------------------------

def runs(label, group) -> dict:
    """{instance: run} of runs/<label>/<group>."""
    k = (label, group)
    if k not in _RUNS:
        _RUNS[k] = {}
        for f in glob.glob(os.path.join(paths.run_dir(label, group), "*.json")):
            with open(f, encoding="utf-8") as fh:
                r = json.load(fh)
            _RUNS[k][r["instance"]] = r
    return _RUNS[k]


def instance(name, group):
    """Route data of an instance (the diesel transform for group "diesel")."""
    if (name, group) not in _INST:
        f = os.path.join(paths.instance_dir(group), name + ".json")
        _INST[(name, group)] = load(f, as_diesel=group == "diesel")[0]
    return _INST[(name, group)]


def cls(name):
    return paths.parse(name)


def ok(r):
    """The run reached the destination without a violation."""
    return r is not None and r.get("completed")


def gap(r, o):
    """Gap (%) of a run to the oracle, route duration plus beta per missed
    window against the oracle's objective; None unless both are feasible."""
    if not (ok(r) and o and o.get("feasible")):
        return None
    ref = o["obj"] - T_START
    return 100.0 * (r["duration"] + BETA_TW * r["misses"] - ref) / ref


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


# -- drawing ---------------------------------------------------------------------

def tint(color, frac=0.80):
    """Blend toward white (frac = white share)."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * frac, g + (1 - g) * frac, b + (1 - b) * frac)


def shade(color, frac=0.35):
    """Blend toward black (frac = black share)."""
    r, g, b = to_rgb(color)
    return (r * (1 - frac), g * (1 - frac), b * (1 - frac))


def save(fig, name, header, rows):
    os.makedirs(paths.RESULTS, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(paths.RESULTS, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(paths.RESULTS, name + ".csv"), "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([header] + [[f"{x:.4f}" if isinstance(x, float) else x
                                              for x in r] for r in rows])
    print(f"results/{name}.pdf")


def skip(name, needs):
    print(f"{name}: no runs to plot yet (needs {needs})")


def same_config(a, b, diesel=False):
    """Same LA configuration; the energy quantile does not apply to a diesel."""
    ca, cb = dict(a.get("config") or {}), dict(b.get("config") or {})
    if diesel:
        ca.pop("energy_quantile", None)
        cb.pop("energy_quantile", None)
    return ca == cb


def paired(lab, tag0, tag1, names):
    """[(name, run on tag0, run on tag1)] of the instances where both runs are
    feasible (and, for LA, of the same configuration).  A tag of None is the
    base route; the variant file of route n is n__tag."""
    g0 = runs(lab, "base" if tag0 is None else tag0)
    g1 = runs(lab, "base" if tag1 is None else tag1)
    key = lambda n, t: n if t in (None, "diesel") else f"{n}__{t}"   # noqa: E731
    out = []
    for n in names:
        a, b = g0.get(key(n, tag0)), g1.get(key(n, tag1))
        if lab == "oracle":
            if a and b and a.get("feasible") and b.get("feasible"):
                out.append((n, a, b))
        elif ok(a) and ok(b) and same_config(a, b, "diesel" in (tag0, tag1)):
            out.append((n, a, b))
    return out


def scope_names(scope, routes=None):
    """Base route names of the classes in `scope`, from the base instances."""
    out = []
    for f in paths.route_files("base", routes or scope["routes"], scope["customers"],
                               scope["windows"]):
        out.append(paths.name_of(f))
    return out


# -- Figure 5 --------------------------------------------------------------------

def fig5():
    """Gap distribution by route class, customer class and method, the window
    classes pooled; the strip under each panel is the infeasibility rate."""
    methods, custs = ["2sp", "greedy", "la"], ["few", "medium", "many"]
    ora = runs("oracle", "base")
    gaps, n_ok, n_bad = {}, {}, {}
    for m in methods:
        for n, r in runs(m, "base").items():
            if r.get("halt_reason") == "no_plan":
                continue
            k = (cls(n)["route"], cls(n)["customers"], m)
            if ok(r):
                n_ok[k] = n_ok.get(k, 0) + 1
                g = gap(r, ora.get(n))
                if g is not None:
                    gaps.setdefault(k, []).append(g)
            else:
                n_bad[k] = n_bad.get(k, 0) + 1
    if not gaps:
        return skip("fig5", "2SP, Greedy, LA and the oracle on base")
    frac = {k: n_bad.get(k, 0) / (n_ok.get(k, 0) + n_bad.get(k, 0))
            for k in set(n_ok) | set(n_bad)}
    fmax = max([f for f in frac.values() if f] or [1.0])
    tops = []
    for v in gaps.values():                       # highest whisker drawn
        a = np.asarray(v)
        q1, q3 = np.percentile(a, [25, 75])
        inside = a[a <= q3 + 1.5 * (q3 - q1)]
        tops.append(float(inside.max()) if inside.size else float(a.max()))
    y_top = 1.06 * max(tops)

    blk, gap_c = 1.35, 1.6                        # method stride, customer-group gap
    grp = len(methods) * blk - 0.35 + gap_c
    x_of = lambda ci, mi: ci * grp + mi * blk    # noqa: E731
    x_max = x_of(len(custs) - 1, len(methods) - 1)
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.11], hspace=0.18, wspace=0.10)
    mains, strips = [], []
    for ri, route in enumerate(ROUTE_CLASSES):
        ax = fig.add_subplot(gs[0, ri], sharey=mains[0] if mains else None)
        axs = fig.add_subplot(gs[1, ri])
        mains.append(ax)
        strips.append(axs)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.tick_params(axis="y", colors=INK, labelsize=7.5, length=2.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(BASELINE)
            ax.spines[side].set_linewidth(0.7)
        for ci, cust in enumerate(custs):
            for mi, m in enumerate(methods):
                v = gaps.get((route, cust, m))
                if not v:
                    continue
                col = COLOR[m]
                bp = ax.boxplot([np.asarray(v)], positions=[x_of(ci, mi)], widths=0.92,
                                showmeans=True, showfliers=False, patch_artist=True,
                                boxprops=dict(edgecolor=col, lw=0.6),
                                whiskerprops=dict(color=col, lw=0.55, alpha=0.85),
                                capprops=dict(lw=0), medianprops=dict(color=shade(col, 0.45), lw=1.2),
                                meanprops=dict(marker="D", markerfacecolor=col, markeredgecolor="white",
                                               markeredgewidth=0.4, markersize=2.8))
                bp["boxes"][0].set_facecolor(col)
        slots = [x_of(ci, mi) for ci in range(len(custs)) for mi in range(len(methods))]
        ax.set_xticks(slots)
        ax.set_xticklabels([])
        ax.tick_params(axis="x", length=1.8, width=0.5, color=MUTED)
        ax.grid(True, axis="x", color="#ececec", lw=0.35, zorder=0)
        for ci in range(len(custs) - 1):
            ax.axvline((ci * grp + len(methods) * blk - 1.35 + (ci + 1) * grp) / 2,
                       color="#bbbbbb", lw=0.7, zorder=0.5)
        ax.set_xlim(-1.2, x_max + 1.2)
        ax.set_title(ROUTE_LABEL[route], fontsize=8.5, color=INK, pad=5)
        axs.set_xlim(-1.2, x_max + 1.2)
        axs.set_ylim(0, 1)
        axs.set_xticks([])
        axs.set_yticks([])
        for s in axs.spines.values():
            s.set_visible(False)
        for ci, cust in enumerate(custs):
            for mi, m in enumerate(methods):
                f = frac.get((route, cust, m))
                if f is not None:
                    axs.add_patch(Rectangle((x_of(ci, mi) - 0.46, 0.30), 0.92, 0.60,
                                            facecolor=INFEAS(min(1.0, f / fmax)),
                                            edgecolor="#8a8a8a", lw=0.35, zorder=3))
            axs.annotate(cust.capitalize(), xy=(ci * grp + (len(methods) * blk - 1.35) / 2, 0.30),
                         xycoords=("data", "axes fraction"), xytext=(0, -3),
                         textcoords="offset points", ha="center", va="top", fontsize=7.5)
        axs.annotate("Customers", xy=(0.5, 0.30), xycoords="axes fraction", xytext=(0, -13),
                     textcoords="offset points", ha="center", va="top", fontsize=7.0, color=MUTED)
        if ri == 0:
            axs.annotate("Infeas.\nrate", xy=(0, 0.60), xycoords="axes fraction", xytext=(-4, 0),
                         textcoords="offset points", ha="right", va="center", fontsize=5.2,
                         linespacing=0.9, color=MUTED)
    mains[0].set_ylim(0, y_top)
    for ax in mains:
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(5))
        ax.grid(which="minor", axis="y", color="#f2f2f2", lw=0.4)
    for ax in mains[1:]:
        ax.tick_params(labelleft=False)
    mains[0].set_ylabel("Gap to oracle (%)", fontsize=8, color=INK)
    handles = [Patch(facecolor=tint(COLOR[m]), edgecolor=COLOR[m], label=LABEL[m]) for m in methods]
    handles.append(Line2D([], [], marker="D", linestyle="none", markerfacecolor=MUTED,
                          markeredgecolor="white", markeredgewidth=0.6, markersize=4.5, label="mean"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=6.5,
               handlelength=1.1, handletextpad=0.4, columnspacing=0.9, bbox_to_anchor=(0.5, 1.0))
    with warnings.catch_warnings():               # the strip axes share no layout grid
        warnings.simplefilter("ignore", UserWarning)
        fig.tight_layout(rect=(0, 0.0, 1, 0.90))
    p = strips[-1].get_position()
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 100 * fmax), cmap=INFEAS),
                      cax=fig.add_axes([p.x1 + 0.008, p.y0, 0.009, p.height]),
                      ticks=[0, 100 * fmax])
    cb.ax.set_yticklabels(["0", f"{100 * fmax:.0f}"])
    cb.outline.set_linewidth(0.3)
    cb.set_label("Infeas. %", fontsize=5, labelpad=1)
    cb.ax.tick_params(labelsize=4.4, length=1.5, width=0.3, pad=1)
    rows = []
    for route in ROUTE_CLASSES:
        for cust in custs:
            for m in methods:
                v = gaps.get((route, cust, m), [])
                k = (route, cust, m)
                rows.append([route, cust, LABEL[m], len(v), mean(v), median(v),
                             100 * frac[k] if k in frac else None])
    save(fig, "fig5_gap", ["route", "customers", "method", "n gap", "mean gap %", "median gap %",
                           "infeasible %"], rows)


# -- Figure 6 --------------------------------------------------------------------

LA_PANEL = dict(routes=("medium", "long"), customers=("few", "many"), windows=("none", "tight"),
                seeds=range(1, 11))


def la_label(S, H, tail):
    return "la" + ("" if (S, H) == (25, 24) else f"_S{S}H{H}") + ("_lp" if tail == "lp" else "")


def la_cell(S, H, tail):
    """(decision time per CS stop, median gap, runs, infeasible share) of one
    configuration on the panel routes; decision time is the median over runs
    of a run's mean time per decision at a charging station."""
    ora = runs("oracle", "base")
    rs = [r for n, r in runs(la_label(S, H, tail), "base").items()
          if cls(n)["route"] in LA_PANEL["routes"] and cls(n)["customers"] in LA_PANEL["customers"]
          and cls(n)["windows"] in LA_PANEL["windows"] and cls(n)["seed"] in LA_PANEL["seeds"]]
    if not rs:
        return None
    cost = median([mean([s for stop, s in r["decisions"] if stop in instance(r["instance"], "base")["_K"]])
                   for r in rs if r.get("decisions")])
    q = median([gap(r, ora.get(r["instance"])) for r in rs])
    if cost is None or q is None:
        return None
    return cost, q, len(rs), sum(not ok(r) for r in rs) / len(rs)


def fig6():
    """Decision time against median gap for the horizon ladder (12, 24, 48 h at
    25 scenarios) and the scenario ladder (10, 25, 50 at 24 h), with MILP and
    LP-relaxed subproblems; marker fill = share of infeasible runs."""
    tails = [("mip", "MILP subpr.", "-", "o", "#1A1A1A"), ("lp", "LP subpr.", "--", "s", "#6A3D9A")]
    ladders = [("Horizon ladder", [(25, 12), (25, 24), (25, 48)], 1, "L", r"$|\Xi|$ held at 25"),
               ("Scenario ladder", [(10, 24), (25, 24), (50, 24)], 0, "S", r"$L$ held at 24 h")]
    panels, rows = [], []
    for title, lad, axis, pfx, held in ladders:
        series = []
        for tail, lbl, ls, mk, col in tails:
            seq = []
            for S, H in lad:
                c = la_cell(S, H, tail)
                if c:
                    seq.append(((S, H)[axis],) + c)
                    rows.append([title, S, H, tail, c[2], c[0], c[1], 100 * c[3]])
            series.append((ls, mk, col, seq))
        panels.append((title, pfx, held, 24 if axis else 25, series))
    pts = [p[1:] for *_x, series in panels for *_s, seq in series for p in seq]
    if not pts:
        return skip("fig6", "the LA configurations on the medium and long base routes, seeds 1-10")
    ymax = max(p[1] for p in pts)
    fmax = max([p[3] for p in pts if p[3]] or [1.0])
    # cost axis broken before a far cluster (more than 2.5 x the rest)
    costs = sorted(p[0] for p in pts)
    _, lo_max, hi_min = max(((b - a, a, b) for a, b in zip(costs, costs[1:])),
                            default=(0.0, costs[-1], None))
    broken = hi_min is not None and hi_min > 2.5 * lo_max
    main_hi = (lo_max if broken else costs[-1]) * 1.20
    t = ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(0, main_hi)
    step = float(t[1] - t[0])

    def tail_lim(series):
        far = [p[1] for *_s, seq in series for p in seq if broken and p[1] >= hi_min]
        return (min(far) - 0.5 * step, max(far) + 0.5 * step) if far else None

    tls = [tail_lim(series) for *_x, series in panels]
    cols, widths = [], []
    for k, tl in enumerate(tls):
        if k:
            cols.append(None)
            widths.append(0.08 * main_hi)
        cols.append((k, "main"))
        widths.append(main_hi)
        if tl:
            cols += [None, (k, "tail")]
            widths += [0.035 * main_hi, tl[1] - tl[0]]
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(6.9, 3.0))
        gs = fig.add_gridspec(1, len(cols), width_ratios=widths, wspace=0.0, left=0.085,
                              right=0.885, top=0.845, bottom=0.155)
        seg = {}
        for j, key in enumerate(cols):
            if key:
                seg[key] = fig.add_subplot(gs[0, j], sharey=seg.get((0, "main")))
        for k, ((title, pfx, held, base_v, series), tl) in enumerate(zip(panels, tls)):
            main, tail = seg[(k, "main")], seg.get((k, "tail"))
            for ax, lim in ((main, (0, main_hi)), (tail, tl)):
                if ax is None:
                    continue
                for ls, mk, col, seq in series:
                    if not seq:
                        continue
                    ax.plot([p[1] for p in seq], [p[2] for p in seq], ls, color=col, lw=1.2, zorder=2)
                    for v, c, q, n, f in seq:
                        ax.plot(c, q, mk, ms=6.4, zorder=4, mec=col, mew=1.4,
                                mfc="none" if n < 5 else INFEAS(min(1.0, f / fmax)))
                        if v == base_v:
                            ax.plot(c, q, "o", ms=9.5, mfc="none", mec=col, lw=0.9, zorder=3)
                        ax.annotate(f"{pfx}{v:g}", (c, q), xytext=(4, 4), textcoords="offset points",
                                    fontsize=5.6, color=col)
                ax.set_xlim(*lim)
                ax.set_ylim(0, ymax * 1.18)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(step))
                ax.xaxis.set_minor_locator(ticker.MultipleLocator(step / 2))
                ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
                ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
                ax.grid(True, which="major", color=GRID, lw=0.6)
                ax.grid(True, which="minor", color=GRID, lw=0.35, alpha=0.6)
                ax.set_axisbelow(True)
                ax.tick_params(labelsize=7)
                ax.tick_params(which="minor", length=2)
                if k:
                    ax.tick_params(labelleft=False)
            main.set_title(title, loc="left", fontsize=8)
            (tail or main).annotate(held, xy=(1.0, 1.0), xycoords="axes fraction", xytext=(-2, 3),
                                    textcoords="offset points", ha="right", va="bottom",
                                    fontsize=5.8, color=MUTED)
            main.set_xlabel("Decision time per CS stop (s)", fontsize=7.5)
            if tail is not None:                  # // marks joining the two segments
                main.spines["right"].set_visible(False)
                tail.spines["left"].set_visible(False)
                tail.tick_params(which="both", left=False, labelleft=False)
                kw = dict(marker=[(-0.5, -1), (0.5, 1)], markersize=5.0, linestyle="none",
                          color=MUTED, mec=MUTED, mew=0.6, clip_on=False, zorder=10)
                main.plot([1, 1], [0, 1], transform=main.transAxes, **kw)
                tail.plot([0, 0], [0, 1], transform=tail.transAxes, **kw)
                mp, tp = main.get_position(), tail.get_position()
                main.xaxis.set_label_coords(((mp.x0 + tp.x1) / 2 - mp.x0) / mp.width, -0.105)
            else:
                main.xaxis.set_label_coords(0.5, -0.105)
        axs = [seg[key] for key in cols if key]
        axs[0].set_ylabel("Gap to hindsight optimum (%)", fontsize=7.5)
        handles = [Line2D([], [], color=col, lw=1.3, ls=ls, marker=mk, ms=5.4, mfc="white", mec=col,
                          mew=1.4) for _t, _l, ls, mk, col in tails]
        handles.append(Line2D([], [], color=MUTED, lw=0, marker="o", ms=8.0, mfc="none", mec=MUTED))
        fig.legend(handles, [t[1] for t in tails] + ["base cell"], frameon=False, fontsize=6.8,
                   loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.005),
                   handlelength=1.6, handletextpad=0.35, columnspacing=1.3, borderpad=0.0)
        p = axs[-1].get_position()
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 100 * fmax), cmap=INFEAS),
                          cax=fig.add_axes([p.x1 + 0.014, p.y0, 0.011, p.height]),
                          ticks=[0, 100 * fmax])
        cb.ax.set_yticklabels(["0", f"{100 * fmax:.0f}"])
        cb.outline.set_linewidth(0.3)
        cb.set_label("Marker fill: infeasible runs (%)", fontsize=5.4, labelpad=2)
        cb.ax.tick_params(labelsize=4.8, length=1.5, width=0.3, pad=1)
        save(fig, "fig6_la_config", ["ladder", "scenarios", "horizon h", "subproblem", "runs",
                                     "decision time per CS stop s", "median gap %", "infeasible %"],
             rows)


# -- Figure 7 --------------------------------------------------------------------

SENS = [("cs30", "30 km", "CS spacing"), ("cs100", "100 km", "CS spacing"),
        ("kw150", "150 kW", "Charger power"), ("kw700", "700 kW", "Charger power"),
        ("kw1000", "1000 kW", "Charger power"), ("kwh300", "300 kWh", "Battery capacity"),
        ("kwh700", "700 kWh", "Battery capacity"), ("kwh900", "900 kWh", "Battery capacity")]
ROUTE_TINT = {"short": 0.55, "medium": 0.28, "long": 0.0}


def duration(lab, r):
    return r["duration"]


def fig7():
    """Mean paired change in route duration of each variant against its base
    route, for the oracle, LA and Greedy, by route class."""
    methods = ["oracle", "la", "greedy"]
    names = scope_names(OAT_SCOPE)
    vals, rows = {}, []
    for tag, lbl, grp in SENS:
        for m in methods:
            for route in ROUTE_CLASSES:
                d = [100 * (duration(m, b) / duration(m, a) - 1)
                     for _n, a, b in paired(m, None, tag, [n for n in names if cls(n)["route"] == route])]
                if d:
                    vals[(tag, m, route)] = mean(d)
                rows.append([grp, lbl, LABEL[m], route, len(d), mean(d)])
    if not vals:
        return skip("fig7", "Greedy, LA and the oracle on base and the one-at-a-time variants")
    groups = [g for _t, _l, g in SENS]
    bounds = [i for i in range(1, len(groups)) if groups[i] != groups[i - 1]]
    x = np.array([i + 0.30 * sum(1 for b in bounds if b <= i) for i in range(len(SENS))])
    series = [(m, r) for m in methods for r in ROUTE_CLASSES]
    w = 0.94 / len(series)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(9.0, 3.3))
        span = ax.get_xaxis_transform()
        for i in range(1, len(SENS)):
            xm = (x[i - 1] + x[i]) / 2
            if i in bounds:
                ax.plot([xm, xm], [-0.19, 1.0], transform=span, color="#8c8c8c", lw=0.8, zorder=0.6,
                        clip_on=False)
            else:
                ax.plot([xm, xm], [0.0, 1.0], transform=span, color="#dcdcdc", lw=0.6, zorder=0.4)
        for xi, (tag, _l, _g) in zip(x, SENS):
            for k, (m, route) in enumerate(series):
                v = vals.get((tag, m, route))
                if v is not None:
                    ax.bar(xi + (k - (len(series) - 1) / 2) * w, v, width=w,
                           color=tint(COLOR[m], ROUTE_TINT[route]) if ROUTE_TINT[route] else COLOR[m],
                           edgecolor=COLOR[m], linewidth=0.35)
        ax.axhline(0, color=INK, lw=0.9)
        lo = min(-2.0, min(vals.values()) - 2.0)
        ax.set_ylim(lo, max(28.0, max(vals.values()) + 2.0))
        half = 0.5 + 0.30 / 2
        ax.set_xlim(x[0] - half, x[-1] + half)
        ax.set_xticks(x, [lbl for _t, lbl, _g in SENS])
        ax.set_ylabel("Change in route duration vs base case (%)")
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax.yaxis.grid(True, which="major", color=GRID, lw=0.6)
        ax.yaxis.grid(True, which="minor", color=GRID, lw=0.35, alpha=0.6)
        ax.tick_params(axis="y", which="minor", length=2)
        ax.set_axisbelow(True)
        for s, e in zip([0] + bounds, bounds + [len(groups)]):
            ax.annotate(groups[s], xy=(float(x[s:e].mean()), 0), xycoords=span, xytext=(0, -22),
                        textcoords="offset points", ha="center", va="top", fontsize=8, color=INK)
        handles = [plt.Rectangle((0, 0), 1, 1, edgecolor=COLOR[m], linewidth=0.5,
                                 facecolor=tint(COLOR[m], ROUTE_TINT[r]) if ROUTE_TINT[r] else COLOR[m])
                   for m, r in series]
        ax.legend(handles, [f"{LABEL[m]} · {r}" for m, r in series], frameon=True, framealpha=0.92,
                  edgecolor="none", facecolor="white", fontsize=7.5, loc="upper right", ncol=3,
                  borderaxespad=0.5, handlelength=1.1, handletextpad=0.4, columnspacing=1.4)
        fig.tight_layout(rect=(0, 0.10, 1, 1))
        save(fig, "fig7_sensitivity", ["axis", "level", "method", "route", "pairs",
                                       "mean change in duration %"], rows)


# -- Figure 8 --------------------------------------------------------------------

def grid_group(b, p):
    """Route group of battery b (kWh) with chargers of power p (kW)."""
    parts = ([f"kwh{b}"] if b != BATTERY_CAPACITY else []) + \
            ([f"kw{p}"] if p != CHARGER_POWER_BASE_KW else [])
    return "_".join(parts) or None


def fig8():
    """Mean paired change in Greedy route duration against the base case, for
    every battery x charger power cell, short and medium routes."""
    packs = sorted({int(BATTERY_CAPACITY), *GRID_KWH})
    powers = sorted({int(CHARGER_POWER_BASE_KW), *GRID_KW})
    routes = ["short", "medium"]
    names = scope_names(OAT_SCOPE, routes)
    mats, rows = {}, []
    for route in routes:
        sel = [n for n in names if cls(n)["route"] == route]
        M = np.full((len(packs), len(powers)), np.nan)
        for i, b in enumerate(packs):
            for j, p in enumerate(powers):
                g = grid_group(b, p)
                if g is None:
                    d = [0.0 for n in sel if ok(runs("greedy", "base").get(n))]
                else:
                    d = [100 * (r1["duration"] / r0["duration"] - 1)
                         for _n, r0, r1 in paired("greedy", None, g, sel)]
                if d:
                    M[i, j] = mean(d)
                rows.append([route, b, p, len(d), mean(d)])
        mats[route] = M
    finite = np.concatenate([m[np.isfinite(m)] for m in mats.values()])
    if not finite.size:
        return skip("fig8", "Greedy on base, the variants and the grid cells")
    cmap = LinearSegmentedColormap.from_list("div", [COLOR["greedy"], "#f4f4f4", COLOR["ro"]])
    vmax = max(float(np.max(np.abs(finite))), 0.5)
    norm = Normalize(vmin=-vmax, vmax=vmax)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(routes), squeeze=False,
                                 figsize=(2.45 * len(routes) + 0.9, 2.45 * len(packs) / len(powers) + 0.95))
        for ax, route in zip(axes[0], routes):
            M = mats[route]
            ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, origin="lower", aspect="equal")
            ax.set_xticks(np.arange(-0.5, len(powers), 1), minor=True)
            ax.set_yticks(np.arange(-0.5, len(packs), 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=2)
            ax.tick_params(which="minor", length=0)
            for i, b in enumerate(packs):
                for j, p in enumerate(powers):
                    if not np.isfinite(M[i, j]):
                        ax.text(j, i, "--", ha="center", va="center", color=MUTED, fontsize=7)
                        continue
                    r_, g_, b_ = cmap(norm(M[i, j]))[:3]
                    ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=7.5,
                            color="white" if 0.2126 * r_ + 0.7152 * g_ + 0.0722 * b_ < 0.5 else INK,
                            fontweight="bold" if grid_group(b, p) is None else "normal")
            bi, bj = packs.index(int(BATTERY_CAPACITY)), powers.index(int(CHARGER_POWER_BASE_KW))
            ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor=BASELINE,
                                       linewidth=1.4, zorder=5))
            ax.set_xticks(range(len(powers)))
            ax.set_xticklabels(powers)
            ax.set_yticks(range(len(packs)))
            ax.set_yticklabels(packs)
            ax.set_xlabel("Charger power (kW)")
            if route == routes[0]:
                ax.set_ylabel("Battery capacity (kWh)")
            ax.set_title(ROUTE_LABEL[route], color=INK)
            for s in ax.spines.values():
                s.set_edgecolor(MUTED)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=list(axes[0]),
                          fraction=0.045, pad=0.02)
        cb.set_label("Duration vs base case (%)", color=INK)
        cb.outline.set_edgecolor(MUTED)
        save(fig, "fig8_battery_power", ["route", "battery kWh", "charger kW", "pairs",
                                         "mean change in duration %"], rows)


# -- Figure 9 --------------------------------------------------------------------

LEVELS = [(None, "base", "Base"), ("kw150", "power", "150"), ("kw700", "power", "700"),
          ("kw1000", "power", "1000"), ("kwh300", "battery", "300"), ("kwh700", "battery", "700"),
          ("kwh900", "battery", "900")]
STACK = [("charge_open", "Charging outside breaks", "#A6461D"),
         ("queue", "Charger queueing", "#DE9350"),
         ("reposition", "Bay repositioning", "#F7DCC0"),
         ("extra_break", "Extra break", "#1F4E6B"),
         ("manoeuvre", "Extra stop manoeuvring", "#3E7FA3"),
         ("rest", "Extra rest", "#86B6D0")]
FAMILY = {"queue": "charge_open", "reposition": "charge_open", "manoeuvre": "extra_break",
          "rest": "extra_break"}
DWELL = ("charging", "queue", "manoeuvre", "reposition", "break", "rest")
BREAK_H = {"b45": 0.75, "b30": 0.5, "b15": 0.25}
REFUEL_STOPS = {"short": 0, "medium": 1, "long": 2}    # diesel fuel stops credited per route
REFUEL_H = (10.0 + 2.0 + 7.0) / 60                     # manoeuvre, queue, pumping


def dwell_run(r):
    """Dwell per component (h) of a policy run, and the charging time inside a
    declared break (the charge, capped at the break's minimum duration)."""
    out = dict.fromkeys(DWELL, 0.0)
    g = 0.0
    for a, d in zip(r["schedule"]["actions"], r["schedule"]["durations"]):
        out["charging"] += d["tauc"]
        out["queue"] += d["tauq"]
        out["manoeuvre"] += d["mstop"] + d["mlay"]
        out["reposition"] += d["mseq"]
        out["break"] += d["taub"]
        out["rest"] += d["taur"]
        if a["break_type"] in BREAK_H:
            g += min(d["tauc"], BREAK_H[a["break_type"]])
    return out, g, r["duration"]


def dwell_oracle(o, fd):
    """Dwell per component (h) of an oracle schedule and its credited charging."""
    out = dict.fromkeys(DWELL, 0.0)
    for s in o["schedule"]:
        i = s["i"]
        act = s["b45"] or s["b15"] or s["b30"] or s["rho1"] or s["rho2"]
        out["break"] += s["taub"]
        out["rest"] += s["taur"]
        if s["is_K"]:
            out["charging"] += s["tauc"]
            out["queue"] += s["tauq"]
            out["reposition"] += s["sigma"] * fd["M_seq"].get(i, 0.0)
            if s["y"] or act:
                out["manoeuvre"] += fd["M_stop"].get(i, 0.0)
        elif i in fd["_L"] and act:
            out["manoeuvre"] += fd["M_lay"].get(i, 0.0)
    return out, sum(s["g"] for s in o["schedule"]), o["schedule"][-1]["ta"] - T_START


def components(ev, di, fuel):
    """EV-minus-diesel dwell as % of the diesel duration (plus its fuel stops):
    charging not inside a break (less the diesel's fuel stops), queue, bay
    repositioning, break time beyond the diesel's, manoeuvres and rest."""
    (e, g, _), (d, _, dur) = ev, di
    base = dur + fuel
    pct = lambda h: 100.0 * h / base     # noqa: E731
    out = {k: pct(e[k] - d[k]) for k in ("queue", "reposition", "manoeuvre", "rest")}
    out["charge_open"] = pct(e["charging"] - g - fuel)
    out["extra_break"] = pct(g + e["break"] - d["break"])
    return out


def drawable(cell):
    """Cell means as non-negative segments with the same total: a negative
    component is netted into the main term of its family."""
    vals = {k: mean(cell[k]) or 0.0 for k, _l, _c in STACK}
    for member, principal in FAMILY.items():
        if vals[member] < 0:
            vals[principal] += vals[member]
            vals[member] = 0.0
    for principal in ("charge_open", "extra_break"):
        if vals[principal] < 0:
            target = max(vals, key=lambda k: vals[k])
            if target != principal:
                vals[target] += vals[principal]
                vals[principal] = 0.0
    return vals


def fig9():
    """Route duration of the electric truck against the same route driven by a
    diesel truck (credited with its fuel stops), per method and design point,
    split by component; route classes pooled."""
    methods = ["oracle", "la", "greedy"]
    names = sorted(runs("oracle", "diesel"))
    cells, rows = {}, []
    for tag, _b, lbl in LEVELS:
        for m in methods:
            cell = {k: [] for k, _l, _c in STACK}
            for n, di, ev in paired(m, "diesel", tag, names):
                fuel = REFUEL_STOPS[cls(n)["route"]] * REFUEL_H
                if m == "oracle":
                    c = components(dwell_oracle(ev, instance(n if tag is None else f"{n}__{tag}",
                                                             "base" if tag is None else tag)),
                                   dwell_oracle(di, instance(n, "diesel")), fuel)
                else:
                    c = components(dwell_run(ev), dwell_run(di), fuel)
                for k, _l, _c in STACK:
                    cell[k].append(c[k])
            if cell["queue"]:
                cells[(tag, m)] = cell
                rows.append([lbl, LABEL[m], len(cell["queue"])] + [mean(cell[k]) for k, _l, _c in STACK]
                            + [sum(mean(cell[k]) for k, _l, _c in STACK)])
    if not cells:
        return skip("fig9", "Greedy, LA and the oracle on diesel, base and the power and battery variants")
    x = np.arange(len(LEVELS), dtype=float)
    for i in range(len(LEVELS)):
        x[i] += 0.55 * sum(1 for j in range(i) if LEVELS[j][1] != LEVELS[j + 1][1])
    w = 0.76 / (len(methods) + 0.10 * (len(methods) - 1))
    total = len(methods) * w + (len(methods) - 1) * 0.10 * w
    offs = [-total / 2 + (k + 0.5) * w + k * 0.10 * w for k in range(len(methods))]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(7.4, 3.6))
        span = ax.get_xaxis_transform()
        for i in range(1, len(LEVELS)):
            xm = (x[i - 1] + x[i]) / 2
            if LEVELS[i][1] != LEVELS[i - 1][1]:
                ax.plot([xm, xm], [-0.26, 1.0], transform=span, color="#8c8c8c", lw=0.8, zorder=0.6,
                        clip_on=False)
            else:
                ax.plot([xm, xm], [0.0, 1.0], transform=span, color="#dcdcdc", lw=0.6, zorder=0.4)
        for li, (tag, _b, _l) in enumerate(LEVELS):
            for mi, m in enumerate(methods):
                px = x[li] + offs[mi]
                ax.annotate(LABEL[m], xy=(px, 0), xycoords=span, xytext=(0, -4),
                            textcoords="offset points", ha="center", va="top", fontsize=5.2,
                            color=COLOR[m])
                cell = cells.get((tag, m))
                if not cell:
                    continue
                vals, bottom, seams = drawable(cell), 0.0, []
                for k, _lab, col in STACK:
                    ax.bar(px, vals[k], width=w, bottom=bottom, color=col, edgecolor="none", zorder=3)
                    bottom += vals[k]
                    if vals[k] > 1e-9:
                        seams.append(bottom)
                for yv in seams[:-1]:
                    ax.plot([px - w / 2, px + w / 2], [yv, yv], color="white", lw=0.3,
                            solid_capstyle="butt", zorder=3.5)
                ax.add_patch(Rectangle((px - w / 2, 0), w, bottom, facecolor="none", edgecolor=COLOR[m],
                                       lw=0.8, zorder=4, joinstyle="miter"))
        ax.axhline(0, color=INK, lw=0.9)
        ax.set_xticks(x, [lbl for _t, _b, lbl in LEVELS], fontsize=8)
        ax.tick_params(axis="x", length=0, pad=13)
        ax.set_xlim(x[0] - 0.75, x[-1] + 0.75)
        for blk, name in (("power", "Charger power (kW)"), ("battery", "Battery capacity (kWh)")):
            xs = [x[i] for i, (_t, b, _l) in enumerate(LEVELS) if b == blk]
            ax.annotate(name, xy=(sum(xs) / len(xs), 0), xycoords=span, xytext=(0, -33),
                        textcoords="offset points", ha="center", va="top", fontsize=8.5, color=INK)
        ax.set_ylabel("Route duration vs. diesel (%)", fontsize=8.5)
        ax.yaxis.set_major_locator(ticker.MultipleLocator(5))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(1))
        ax.yaxis.grid(True, which="major", color=GRID, lw=0.6)
        ax.yaxis.grid(True, which="minor", color=GRID, lw=0.35, alpha=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", which="major", length=3.2, width=0.7, labelsize=8, color=BASELINE)
        ax.tick_params(axis="y", which="minor", length=1.8, width=0.5, color=BASELINE)
        for sp in ax.spines.values():
            sp.set_edgecolor(BASELINE)
            sp.set_linewidth(0.7)
        ax.set_ylim(0, 40)
        ax.legend(handles=[Patch(facecolor=c, edgecolor="white", lw=0.5, label=lab) for _k, lab, c in STACK],
                  frameon=True, framealpha=0.95, edgecolor="none", facecolor="white", fontsize=6.4,
                  ncol=2, loc="upper right", handlelength=1.0, handletextpad=0.4, columnspacing=1.0,
                  labelspacing=0.35, borderpad=0.45)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        save(fig, "fig9_diesel", ["level", "method", "pairs"] + [f"{lab} %" for _k, lab, _c in STACK]
             + ["total %"], rows)


FIGURES = dict(fig5=fig5, fig6=fig6, fig7=fig7, fig8=fig8, fig9=fig9)


def main():
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()


if __name__ == "__main__":
    main()
