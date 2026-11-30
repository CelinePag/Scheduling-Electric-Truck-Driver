"""Extensive form of the two-stage stochastic program over a set of scenarios.

First stage, shared by all scenarios: where to charge (y), which break (b45,
b15, b30) and which daily rest (rho1, rho2) to take, and the 10 h driving days
(z, q_ext).  Second stage, one copy per scenario: times, energies, driving-time
counters and activity durations.  The objective is the mean over scenarios of
the arrival time plus beta per missed window ("mean"), or its maximum
("max").  With one scenario, "max" is the deterministic full-route model: the
robust plan (box worst case) and the nominal plan (nominal travel times) are
solved this way.  share_durations=True also ties the durations across
scenarios.
"""
from __future__ import annotations

import pyomo.environ as pyo

from .milp import _params, solve
from .settings import BETA_TW


def build(d: dict, scenarios: list[dict], objective: str = "mean",
          share_durations: bool = False) -> pyo.ConcreteModel:
    S = list(range(len(scenarios)))
    m = pyo.ConcreteModel()
    _params(m, d)
    N, C, K, R, Rseg = d["N"], d["C"], d["K"], d["R"], d["Rseg"]
    I, K_set, C_set, L_set = list(d["I"]), set(K), set(C), set(d["L"])
    M_lay, M_drv, M_sd, M_sw = d["M_lay"], d["M_drv"], d["M_sd"], d["M_sw"]
    M_h = d.get("M_h", d["Tspr2"])
    Tspr1, Tspr2 = float(d["Tspr1"]), float(d["Tspr2"])
    nn, b = pyo.NonNegativeReals, pyo.Binary

    m.Scen = pyo.Set(initialize=S, ordered=True)
    m.D_sc = pyo.Param(m.Legs, m.Scen, default=0.0, initialize={
        (i, s): scenarios[s]["D"].get(i, d["D"].get(i, 0.0)) for s in S for i in range(N)})
    m.E_sc = pyo.Param(m.Legs, m.Scen, default=0.0, initialize={
        (i, s): scenarios[s]["E"].get(i, d["E"].get(i, 0.0)) for s in S for i in range(N)})

    # first stage
    m.y = pyo.Var(m.Kset, domain=b)
    for v in ("x_b45", "x_b15", "x_b30", "rho1", "rho2", "phi", "z", "q_ext"):
        setattr(m, v, pyo.Var(m.I, domain=b))
    for v in (m.x_b45, m.x_b15, m.x_b30, m.rho1, m.rho2):
        v[0].fix(0)
        v[N].fix(0)
    # second stage
    for v in ("ta", "td", "ea", "ed", "cd", "sd", "sw"):
        setattr(m, v, pyo.Var(m.I, m.Scen, domain=nn))
    m.tauc = pyo.Var(m.Kset, m.Scen, domain=nn)
    for v in ("taub", "taub_hat", "taur"):
        setattr(m, v, pyo.Var(m.I, m.Scen, domain=nn))
    m.lam_a = pyo.Var(m.Kset, m.Rset, m.Scen, domain=nn)
    m.lam_d = pyo.Var(m.Kset, m.Rset, m.Scen, domain=nn)
    m.mu_a = pyo.Var(m.Kset, m.RsegS, m.Scen, domain=b)
    m.mu_d = pyo.Var(m.Kset, m.RsegS, m.Scen, domain=b)
    m.sigma = pyo.Var(m.Kset, m.Scen, domain=b)
    m.v = pyo.Var(m.Kset, m.Scen, domain=b)
    for v in ("l1", "l2", "l4"):
        setattr(m, v, pyo.Var(m.I, m.Scen, domain=nn))
    m.g = pyo.Var(m.Kset, m.Scen, domain=nn)
    m.h = pyo.Var(m.I, m.Scen, domain=nn)
    m.l5 = pyo.Var(m.I, m.Scen, domain=nn)
    m.delta = pyo.Var(m.Cset, m.Scen, domain=b)

    beta = float(d.get("beta", BETA_TW))
    cost = lambda s: m.ta[N, s] + beta * sum(m.delta[i, s] for i in C)      # noqa: E731
    if objective == "max":
        m.theta = pyo.Var(domain=pyo.Reals)
        m.epigraph = pyo.Constraint(m.Scen, rule=lambda m, s: m.theta >= cost(s))
        m.obj = pyo.Objective(expr=m.theta, sense=pyo.minimize)
    else:
        m.obj = pyo.Objective(expr=sum(cost(s) for s in S) / len(S), sense=pyo.minimize)

    skip = pyo.Constraint.Skip
    xsum = lambda m, i: m.x_b45[i] + m.x_b15[i] + m.x_b30[i] + m.rho1[i] + m.rho2[i]  # noqa: E731
    xbrk = lambda m, i: m.x_b45[i] + m.x_b15[i] + m.x_b30[i]                          # noqa: E731
    ri = lambda m, i: m.x_b45[i] + m.x_b30[i] + m.rho1[i] + m.rho2[i]                 # noqa: E731
    rho = lambda m, i: m.rho1[i] + m.rho2[i]                                           # noqa: E731

    # first-stage constraints
    m.init_phi = pyo.Constraint(expr=m.phi[0] == 0)
    m.one_brk = pyo.Constraint(m.I, rule=lambda m, i: xsum(m, i) <= 1)
    m.split_ord = pyo.Constraint(m.I, rule=lambda m, i: m.x_b30[i] <= m.phi[i])
    m.rst_lim = pyo.Constraint(expr=sum(m.rho2[i] for i in I) <= int(d["rho_bar"]))
    m.init_z = pyo.Constraint(expr=m.z[0] == 0)
    m.z_persist = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else
                                 m.z[i + 1] >= m.z[i] - m.rho1[i] - m.rho2[i])
    m.q_ext_lb = pyo.Constraint(m.I, rule=lambda m, i:
                                m.q_ext[i] >= m.z[i] + m.rho1[i] + m.rho2[i] - 1)
    m.ext_budget = pyo.Constraint(expr=sum(m.q_ext[i] for i in I) + m.z[N] <= int(d["ext_bar"]))
    m.phi1 = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else (
        m.phi[i + 1] >= m.phi[i] + m.x_b15[i] - m.x_b30[i] - m.x_b45[i] - m.rho1[i] - m.rho2[i]))
    m.phi2 = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else
                            m.phi[i + 1] <= m.phi[i] + m.x_b15[i])
    m.phi3 = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else (
        m.phi[i + 1] <= 1 - m.x_b30[i] - m.x_b45[i] - m.rho1[i] - m.rho2[i]))

    # initial and final conditions
    sc = m.Scen
    m.init_ta = pyo.Constraint(sc, rule=lambda m, s: m.ta[0, s] == d.get("T_START", 0.0))
    m.init_ea = pyo.Constraint(sc, rule=lambda m, s: m.ea[0, s] == d["E0"])
    m.init_cd = pyo.Constraint(sc, rule=lambda m, s: m.cd[0, s] == 0.0)
    m.init_sd = pyo.Constraint(sc, rule=lambda m, s: m.sd[0, s] == 0.0)
    m.init_sw = pyo.Constraint(sc, rule=lambda m, s: m.sw[0, s] == 0.0)
    m.init_h = pyo.Constraint(sc, rule=lambda m, s: m.h[0, s] == 0.0)
    m.td_orig = pyo.Constraint(sc, rule=lambda m, s: m.td[0, s] == m.ta[0, s])
    m.ed_orig = pyo.Constraint(sc, rule=lambda m, s: m.ed[0, s] == m.ea[0, s])
    m.td_dest = pyo.Constraint(sc, rule=lambda m, s: m.td[N, s] == m.ta[N, s])
    m.ed_dest = pyo.Constraint(sc, rule=lambda m, s: m.ed[N, s] == m.ea[N, s])
    m.taub0 = pyo.Constraint(sc, rule=lambda m, s: m.taub[0, s] == 0.0)
    m.taubN = pyo.Constraint(sc, rule=lambda m, s: m.taub[N, s] == 0.0)
    m.taur0 = pyo.Constraint(sc, rule=lambda m, s: m.taur[0, s] == 0.0)
    m.taurN = pyo.Constraint(sc, rule=lambda m, s: m.taur[N, s] == 0.0)

    # time
    CS = [(i, s) for i in C for s in S]
    LS = [(i, s) for i in sorted(L_set) for s in S]
    m.time_prop = pyo.Constraint(m.I, sc, rule=lambda m, i, s: skip if i >= N else
                                 m.ta[i + 1, s] == m.td[i, s] + m.D_sc[i, s])
    m.td_C = pyo.Constraint(CS, rule=lambda m, i, s:
                            m.td[i, s] == m.ta[i, s] + m.S[i] + m.taub[i, s] + m.taur[i, s])
    m.td_K = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.td[i, s] == (
        m.ta[i, s] + m.v[i, s] * m.Mstop[i] + m.Q_nom[i] * m.y[i] + m.tauc[i, s] + m.taub[i, s]
        + m.taur[i, s] + m.sigma[i, s] * m.Mseq[i]))
    if L_set:
        m.td_L = pyo.Constraint(LS, rule=lambda m, i, s: m.td[i, s] == (
            m.ta[i, s] + M_lay.get(i, 0.0) * xsum(m, i) + m.taub[i, s] + m.taur[i, s]))
    m.tw_early = pyo.Constraint(CS, rule=lambda m, i, s: m.ta[i, s] >= m.Wha[i] - m.H * m.delta[i, s])
    m.tw_late = pyo.Constraint(CS, rule=lambda m, i, s: m.ta[i, s] <= m.Whf[i] + m.H * m.delta[i, s])

    # energy
    m.soc_prop = pyo.Constraint(m.I, sc, rule=lambda m, i, s: skip if i >= N else
                                m.ea[i + 1, s] == m.ed[i, s] - m.E_sc[i, s])
    m.soc_nc_C = pyo.Constraint(CS, rule=lambda m, i, s: m.ed[i, s] == m.ea[i, s])
    if L_set:
        m.soc_nc_L = pyo.Constraint(LS, rule=lambda m, i, s: m.ed[i, s] == m.ea[i, s])
    m.soc_mono_K = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.ed[i, s] >= m.ea[i, s])
    m.soc_lb = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.ea[i, s] >= m.Emin)
    m.soc_ub = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.ed[i, s] <= m.Ecap)
    m.chg_act = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.tauc[i, s] <= m.TK * m.y[i])
    m.chg_act2 = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.tauc[i, s] >= 0.25 * m.y[i])
    m.chg_nofree = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s:
                                  m.ed[i, s] - m.ea[i, s] <= (m.Ecap - m.Emin) * m.y[i])

    # piecewise-linear charging curve
    Rl, top = sorted(R), max(Rseg)
    mid = [(i, k, s) for i in K for k in Rseg[:-1] for s in S]
    m.pwl_ea = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s:
                              m.ea[i, s] == sum(m.lam_a[i, k, s] * m.Ebar[k] for k in R))
    m.pwl_ed = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s:
                              m.ed[i, s] == sum(m.lam_d[i, k, s] * m.Ebar[k] for k in R))
    m.pwl_tc = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.tauc[i, s] == (
        sum(m.lam_d[i, k, s] * m.Tbar[k] for k in R) - sum(m.lam_a[i, k, s] * m.Tbar[k] for k in R)))
    m.pwl_ca = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: sum(m.lam_a[i, k, s] for k in R) == 1)
    m.pwl_cd_c = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: sum(m.lam_d[i, k, s] for k in R) == 1)
    m.pwl_sa = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: sum(m.mu_a[i, k, s] for k in Rseg) == 1)
    m.pwl_sd = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: sum(m.mu_d[i, k, s] for k in Rseg) == 1)
    m.sos2_lo_a = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s:
                                 m.lam_a[i, Rl[0], s] <= m.mu_a[i, Rl[1], s])
    m.sos2_hi_a = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s:
                                 m.lam_a[i, Rl[-1], s] <= m.mu_a[i, top, s])
    m.sos2_lo_d = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s:
                                 m.lam_d[i, Rl[0], s] <= m.mu_d[i, Rl[1], s])
    m.sos2_hi_d = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s:
                                 m.lam_d[i, Rl[-1], s] <= m.mu_d[i, top, s])
    m.sos2_mid_a = pyo.Constraint(mid, rule=lambda m, i, k, s:
                                  m.lam_a[i, k, s] <= m.mu_a[i, k, s] + m.mu_a[i, k + 1, s])
    m.sos2_mid_d = pyo.Constraint(mid, rule=lambda m, i, k, s:
                                  m.lam_d[i, k, s] <= m.mu_d[i, k, s] + m.mu_d[i, k + 1, s])

    # activity at a charger, charge-then-break/rest (sigma), charging credited as break (g)
    m.v_lb_y = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.v[i, s] >= m.y[i])
    m.v_lb_xr = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.v[i, s] >= xsum(m, i))
    m.v_ub = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.v[i, s] <= m.y[i] + xsum(m, i))
    m.sigma_ub_y = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.sigma[i, s] <= m.y[i])
    m.sigma_lb_r = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s:
                                  m.sigma[i, s] >= m.y[i] + m.rho1[i] + m.rho2[i] - 1)
    m.sigma_ub_xr = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.sigma[i, s] <= xsum(m, i))
    m.sigma_lb_brk = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.sigma[i, s] >= (
        m.Tb45 * m.x_b45[i] + m.Tb15 * m.x_b15[i] + m.Tb30 * m.x_b30[i] - m.tauc[i, s]) / m.Tb45
        - (1 - m.y[i]))
    m.g_ub1 = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.g[i, s] <= m.tauc[i, s])
    m.g_ub2 = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.g[i, s] <= m.TK * xbrk(m, i))
    m.g_ub3 = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.g[i, s] <= m.TK * (1 - m.sigma[i, s]))
    m.g_lb = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s: m.g[i, s] >= (
        m.tauc[i, s] - m.TK * (1 - xbrk(m, i)) - m.TK * m.sigma[i, s]))
    non_k = [(i, s) for i in I if i not in K_set for s in S]
    m.qb_K = pyo.Constraint(m.Kset, sc, rule=lambda m, i, s:
                            m.taub_hat[i, s] == m.taub[i, s] + m.g[i, s])
    m.qb_nonK = pyo.Constraint(non_k, rule=lambda m, i, s: m.taub_hat[i, s] == m.taub[i, s])

    # break and rest durations
    m.brk45 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.taub_hat[i, s] >= m.Tb45 * m.x_b45[i])
    m.brk15 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.taub_hat[i, s] >= m.Tb15 * m.x_b15[i])
    m.brk30 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.taub_hat[i, s] >= m.Tb30 * m.x_b30[i])
    m.brk_ub = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.taub[i, s] <= m.Tspr2 * xbrk(m, i))
    m.rst1 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.taur[i, s] >= m.Tr1 * m.rho1[i])
    m.rst2 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.taur[i, s] >= m.Tr2 * m.rho2[i])
    m.rst_ub = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.taur[i, s] <= m.H * rho(m, i))

    # driving-time counters: continuous cd, daily sd, working sw, spread h
    m.l1u1 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.l1[i, s] <= M_drv * ri(m, i))
    m.l1u2 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.l1[i, s] <= m.cd[i, s])
    m.l1lb = pyo.Constraint(m.I, sc, rule=lambda m, i, s:
                            m.l1[i, s] >= m.cd[i, s] - M_drv * (1 - ri(m, i)))
    m.cd_prop = pyo.Constraint(m.I, sc, rule=lambda m, i, s: skip if i >= N else
                               m.cd[i + 1, s] == m.cd[i, s] + m.D_sc[i, s] - m.l1[i, s])
    m.cd_ub = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.cd[i, s] <= m.Tdrv_cons)
    m.l2u1 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.l2[i, s] <= M_sd * rho(m, i))
    m.l2u2 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.l2[i, s] <= m.sd[i, s])
    m.l2lb = pyo.Constraint(m.I, sc, rule=lambda m, i, s:
                            m.l2[i, s] >= m.sd[i, s] - M_sd * (1 - rho(m, i)))
    m.sd_prop = pyo.Constraint(m.I, sc, rule=lambda m, i, s: skip if i >= N else
                               m.sd[i + 1, s] == m.sd[i, s] + m.D_sc[i, s] - m.l2[i, s])
    m.sd_ub = pyo.Constraint(m.I, sc, rule=lambda m, i, s:
                             m.sd[i, s] <= m.Tdrv_sh1 + (m.Tdrv_sh2 - m.Tdrv_sh1) * m.z[i])

    def work(m, j, s):
        if j in K_set:
            return (m.v[j, s] * m.Mstop[j] + m.Q_nom[j] * m.y[j] + (m.tauc[j, s] - m.g[j, s])
                    + m.sigma[j, s] * m.Mseq[j])
        if j in C_set:
            return d["S"].get(j, 0.0)
        if j in L_set:
            return M_lay.get(j, 0.0) * xsum(m, j)
        return 0.0

    m.l4u1 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.l4[i, s] <= M_sw * rho(m, i))
    m.l4u2 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.l4[i, s] <= m.sw[i, s])
    m.l4lb = pyo.Constraint(m.I, sc, rule=lambda m, i, s:
                            m.l4[i, s] >= m.sw[i, s] - M_sw * (1 - rho(m, i)))
    m.sw_prop = pyo.Constraint(m.I, sc, rule=lambda m, i, s: skip if i >= N else (
        m.sw[i + 1, s] == m.sw[i, s] - m.l4[i, s] + m.D_sc[i, s] + work(m, i + 1, s)))

    o = lambda m, i, s: m.td[i, s] - m.ta[i, s] - m.taur[i, s]                # noqa: E731
    m.h_prop = pyo.Constraint(m.I, sc, rule=lambda m, i, s: skip if i >= N else
                              m.h[i + 1, s] == m.h[i, s] + o(m, i, s) + m.D_sc[i, s] - m.l5[i, s])
    m.l5u1 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.l5[i, s] <= M_h * rho(m, i))
    m.l5u2 = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.l5[i, s] <= m.h[i, s] + o(m, i, s))
    m.l5lb = pyo.Constraint(m.I, sc, rule=lambda m, i, s:
                            m.l5[i, s] >= m.h[i, s] + o(m, i, s) - M_h * (1 - rho(m, i)))
    m.spread_prerest = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.h[i, s] + o(m, i, s) <= (
        Tspr1 + (Tspr2 - Tspr1) * m.rho2[i] + Tspr2 * (1 - rho(m, i))))
    m.spread_ub = pyo.Constraint(m.I, sc, rule=lambda m, i, s: m.h[i, s] <= Tspr2)
    m.spread_term = pyo.Constraint(sc, rule=lambda m, s: m.h[N, s] <= Tspr1)

    if share_durations and len(S) > 1:
        rest = S[1:]
        m.na_tauc = pyo.Constraint(m.Kset, rest, rule=lambda m, i, s: m.tauc[i, s] == m.tauc[i, 0])
        m.na_taub = pyo.Constraint(m.I, rest, rule=lambda m, i, s: m.taub[i, s] == m.taub[i, 0])
        m.na_taur = pyo.Constraint(m.I, rest, rule=lambda m, i, s: m.taur[i, s] == m.taur[i, 0])
    return m


def solve_model(m, time_limit=7200, mip_gap=0.005, heuristics=0.2) -> dict:
    """Solve; returns status, objective, best bound and final MIP gap."""
    status, res = solve(m, time_limit, mip_gap, options=dict(Heuristics=heuristics))
    out = dict(status=status, feasible=False, obj=None, bound=None, gap=None)
    if status not in ("optimal", "feasible", "maxTimeLimit"):
        return out
    try:
        obj = pyo.value(m.obj)
    except Exception:
        return out
    try:
        bound = float(res.problem[0].lower_bound)
    except Exception:
        bound = None
    gap = (abs(obj - bound) / max(abs(obj), 1e-10)
           if bound is not None and abs(bound) < 1e18 else (0.0 if status == "optimal" else None))
    return dict(status=status, feasible=True, obj=obj, bound=bound, gap=gap)


def plan_of(m, d: dict, with_durations: bool = False) -> list[dict]:
    """The first-stage plan: per stop y, break_type, rest_type, and (for a
    plan executed as is) the durations of scenario 0."""
    K = set(d["K"])
    out = []
    for i in d["I"]:
        x = {k: round(pyo.value(getattr(m, k)[i])) for k in ("x_b45", "x_b15", "x_b30",
                                                             "rho1", "rho2")}
        e = dict(i=i, y=round(pyo.value(m.y[i])) if i in K else 0,
                 break_type="b45" if x["x_b45"] else "b15" if x["x_b15"] else
                 "b30" if x["x_b30"] else None,
                 rest_type="r1" if x["rho1"] else "r2" if x["rho2"] else None)
        if with_durations:
            e.update(tauc=float(pyo.value(m.tauc[i, 0])) if i in K else 0.0,
                     taub=float(pyo.value(m.taub[i, 0])), taur=float(pyo.value(m.taur[i, 0])),
                     tauq=d["Q"].get(i, 0.0) * e["y"] if i in K else 0.0,
                     sigma=round(pyo.value(m.sigma[i, 0])) if i in K else 0)
        out.append(e)
    return out
