#!/usr/bin/env bash
# Every experiment of the paper, in order.  Each step skips the routes it has
# already done; split a step over machines with --slice i/n.
set -e
PY=${PY:-python}

# 1. instances: the routes of the paper are in data/instances (this only
#    regenerates missing ones)
$PY -m src.instances base
$PY -m src.instances oat
$PY -m src.instances grid

# 2. base case: 900 routes
for m in oracle greedy la ro 2sp; do
  $PY -m src.run $m base
done
# nominal plan on short and medium routes, raw and behind the safeguard
$PY -m src.run det base --routes short,medium
$PY -m src.run det base --routes short,medium --safeguard

# 3. look-ahead configurations: MIP and LP-relaxed tail
PANEL="--routes medium,long --customers few,many --windows none,tight --seeds 1-10"
$PY -m src.run la base $PANEL --tail lp
for cfg in "10 24" "50 24" "25 12" "25 48"; do
  read -r S H <<< "$cfg"
  for tail in mip lp; do
    $PY -m src.run la base $PANEL --scenarios "$S" --horizon "$H" --tail $tail
  done
done

# 4. one-at-a-time variants (300 routes each)
for tag in cs30 cs100 kw150 kw700 kw1000 kwh300 kwh700 kwh900; do
  for m in oracle greedy la; do
    $PY -m src.run $m $tag
  done
done

# 5. battery x charger power grid (200 routes each)
for b in 300 700 900; do
  for p in 150 700 1000; do
    $PY -m src.run greedy kwh${b}_kw${p}
  done
done

# 6. diesel truck on the routes of the variants
for m in oracle greedy la; do
  $PY -m src.run $m diesel --customers few,many --windows none,tight
done

# 7. figures, in results/
$PY -m src.figures
