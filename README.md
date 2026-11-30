# Scheduling of driver activities for long-distance electric truck operations under uncertainty

Céline Pagnier<sup>1</sup>, Margaux Nattaf<sup>2</sup>, Marie-Laure Espinouse<sup>2</sup>,
Cyrille Briand<sup>3</sup>, Steffen J.S. Bakker<sup>1</sup>

<sup>1</sup> Department of Industrial Economics and Technology Management, Norwegian University of
Science and Technology, Trondheim, Norway<br>
<sup>2</sup> Univ. Grenoble Alpes, CNRS, Institute of Engineering Univ. Grenoble Alpes, G-SCOP,
Grenoble, France<br>
<sup>3</sup> Univ Toulouse, CNRS, LAAS-CNRS, Toulouse, France

Code and instances for the experiments of the paper.

A battery electric truck drives a long route with customers, charging stations
and rest areas.  At every stop the driver may charge, take a break or a daily
rest, under the EU driving-time rules (Regulation (EC) No 561/2006), while
travel times are uncertain.  The policies are compared on the same
realizations of the travel times:

| method | |
|---|---|
| Greedy | rule-of-thumb driver: stops only when forced, charges to full |
| LA | rolling-horizon look-ahead: at every stop, each action is scored by a MILP over the next 24 h for 25 travel-time scenarios |
| RO | robust plan: the full-route MILP at the worst case of every leg, executed as is |
| 2SP | two-stage stochastic plan over 25 scenarios; durations re-optimized en route, activities added if needed |
| DET | expected-value (EV) plan: the full-route MILP at average travel times, executed as is, with or without a safeguard |
| Oracle | the full-route MILP with the realized travel times known (hindsight benchmark) |

## Requirements

* Python 3.11 or later, and `pip install -r requirements.txt`
* Gurobi with a licence, and `pip install gurobipy` at the version of your
  licence.  Pyomo runs Gurobi through `gurobipy`, or through Gurobi's
  `gurobi.sh` (`gurobi.bat` on Windows) if that is on the `PATH`.

The runs of the paper used Gurobi 12.0.2.  This code was checked with
Python 3.11, numpy 1.26, Pyomo 6.6, matplotlib 3.10 and Gurobi 11.0.

## Instances

`data/instances/` holds every route of the paper.  Each file has the route
data (`instance`) and the realized travel time and energy of every leg
(`D_real`, `E_real`), on which every method is evaluated.

| folder | routes |
|---|---|
| `base/` | the 900 base routes: 3 route lengths x 3 customer counts x 4 time-window classes x 25 seeds |
| `oat/<variant>/` | the one-at-a-time variants of Section 8 (charging station spacing `cs30 cs100`, charger power `kw150 kw700 kw1000`, battery capacity `kwh300 kwh700 kwh900`), 300 routes each: every route length, few and many customers, no and tight windows |
| `grid/<battery_power>/` | the battery x charger power grid `kwh{300,700,900}_kw{150,700,1000}`, 200 routes each: short and medium routes, few and many customers, no and tight windows |

A variant keeps the customers, queues and travel-time draw of its base route.
The diesel runs use the base routes.

## Code

| module | |
|---|---|
| `src/settings.py` | constants: driving-time rules, energy consumption, charging curve, travel-time distribution |
| `src/instances.py` | routes: generation, one-at-a-time variants, battery x power grid, diesel truck, loading |
| `src/vehicle.py` | simulator: the state transition of one stop and the checks of the rules |
| `src/rules.py` | actions available at a stop, one-step checks, safeguard |
| `src/milp.py` | MILP of the full route and of the look-ahead window (MIP or LP-relaxed tail) |
| `src/twosp.py` | extensive form of the two-stage program (also the RO and DET plans, with one scenario) |
| `src/plans.py` | RO, DET and 2SP: plan, then execution as is or with duration recourse |
| `src/lookahead.py` | look-ahead policy |
| `src/greedy.py` | greedy heuristic |
| `src/oracle.py` | hindsight oracle |
| `src/run.py` | runs a method on a group of routes |
| `src/figures.py` | the figures of the paper |

## Running the experiments

`bash run_experiments.sh` runs every experiment in order: instances, base
case, look-ahead configurations, one-at-a-time variants, battery x power grid,
diesel truck, then the figures.  A single step is, for example,

```
python -m src.run la base --workers 8
python -m src.run la base --routes medium,long --scenarios 10 --tail lp
python -m src.run det base --routes short,medium --safeguard
python -m src.figures fig5
```

Each step skips the routes it has already done and can be split over
machines with `--slice i/n`.  Everything is read and written next to the
code.  `CAB_HOME` moves all three folders below: copy `data/` there first,
or step 1 of `run_experiments.sh` regenerates the routes (see
Reproducibility).

```
data/instances/          routes: base/, oat/<variant>/, grid/<battery_power>/
runs/<method>/<group>/   one result per route (outcome, duration, violations, schedule)
results/                 the figures (.pdf, .png, and their values as .csv)
```

Groups are `base` (900 routes), `diesel` (base routes driven by a diesel
truck), the one-at-a-time variants `cs30 cs100 kw150 kw700 kw1000 kwh300
kwh700 kwh900` and the grid cells `kwh{300,700,900}_kw{150,700,1000}`.

The LA, RO, 2SP and oracle runs dominate the computation.  An LA decision
takes about a minute with 8 parallel solves, so the base case alone needs
about 1,200 hours; RO, 2SP and the oracle stop at 2 hours per route.

## Figures of the paper

| paper | command | runs it reads |
|---|---|---|
| Figure 5 | `python -m src.figures fig5` | 2SP, Greedy, LA and the oracle on `base` |
| Figure 6 | `python -m src.figures fig6` | the LA configurations on the medium and long `base` routes, seeds 1-10 |
| Figure 7 | `python -m src.figures fig7` | Greedy, LA and the oracle on `base` and the one-at-a-time variants |
| Figure 8 | `python -m src.figures fig8` | Greedy on `base`, the variants and the grid cells |
| Figure 9 | `python -m src.figures fig9` | Greedy, LA and the oracle on `diesel`, `base` and the power and battery variants |

Figures 1 to 4 are diagrams.  The validation on the R15-PGLT benchmark
(Appendix B) is not part of this repository.

## Reproducibility

* The instance files are those of the paper.  `python -m src.instances`
  regenerates them from the seeds with the same geometry, queues and realized
  travel times, but the time windows are centred on a schedule found by a
  MILP with a 5 % gap and a 2-minute limit, so their position can vary
  slightly between machines.
* The LA and 2SP seed their scenarios by route (`--seed`); the runs of the
  paper drew them without a seed, so repeated runs on the same realization
  differ slightly.  Solves that stop at a time limit can also differ between
  machines.
* Greedy, the safeguard and the execution of a given plan are deterministic.
