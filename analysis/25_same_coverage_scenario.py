"""Step 25 - Equal coverage for a named scenario: each bus option vs a van (and van + drones) serving exactly the
same households (run after steps 12-20 of that scenario, e.g. MODES_SCENARIO=base2_s20 python 25_same_coverage_scenario.py).

For every bus chain (Bus + drones LOW / MID, Bus + ground robots) the households it serves in the day are taken from
the scenario's step 17 / 19 outputs. On exactly those households we run the van with driver (step 13 tours) and van +
drones (step 15, each class, step-15 radius rule) with the scenario's settings, and compare cost per delivery.
Break-even fee on the same households = van cost there - bus chain cost without the fee.

Writes results/modes_<scenario>/same_coverage.csv.
"""
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from modes_common import BUS, COUNTIES, DRONES, OUT, SCENARIO, houses

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


vanm, vdm = load("13_mode_van"), load("15_mode_van_drones")
bd, bdh = pd.read_csv(OUT / "bus_drones.csv"), pd.read_csv(OUT / "bus_drones_houses.csv")
br, brh = pd.read_csv(OUT / "bus_robots.csv"), pd.read_csv(OUT / "bus_robots_houses.csv")

rows = []
for county in COUNTIES:
    h = houses(county)
    D, Tm = vanm.van_matrices(county, h)
    pos = {i: k + 1 for k, i in enumerate(h.house_id)}
    sets = [(f"Bus + drones · {k}", bd[(bd.county == county) & (bd.variant == k)].iloc[0],
             bdh[(bdh.county == county) & (bdh.variant == k) & (bdh.status == "served")].house_id)
            for k in sorted(bd[bd.county == county].variant.unique())]
    sets.append(("Bus + robots", br[br.county == county].iloc[0],
                 brh[(brh.county == county) & (brh.status == "served")].house_id))
    for chain, b, ids in sets:
        ids = set(ids)
        if not ids:
            continue
        hh = h[h.house_id.isin(ids)].reset_index(drop=True)
        idx = np.r_[0, [pos[i] for i in hh.house_id]]
        tr = vanm.greedy_tours(county, hh, D[np.ix_(idx, idx)], Tm[np.ix_(idx, idx)])
        v = [x for x in vanm.cost_rows(county, hh, tr) if x["staffing"] == "driver"][0]
        P = vdm.prepare(county, keep=list(ids))
        vd = {}
        for k in DRONES:
            runs = []
            for rho in vdm.RHOS:
                try:
                    runs.append(vdm.evaluate(P, k, rho)[0])
                except (AssertionError, ValueError):
                    pass
            if runs:
                top = max(r["covered"] for r in runs)
                vd[k] = min((r for r in runs if r["covered"] >= top - 0.002 * len(ids)),
                            key=lambda r: r["cost_per_delivery"])
        kbest = min(vd, key=lambda k: vd[k]["cost_per_delivery"]) if vd else None
        nonfee = b.cost_per_delivery - BUS["fee"]
        rows.append(dict(scenario=SCENARIO, county=county, chain=chain, households=len(ids),
                         share_pct=round(100 * len(ids) / len(h), 1), bus_cost=b.cost_per_delivery,
                         bus_cost_without_fee=round(nonfee, 2), fee=BUS["fee"],
                         van_cost=v["cost_per_delivery"], vans=v["vehicles"],
                         van_drones_class=kbest, van_drones_cost=vd[kbest]["cost_per_delivery"] if kbest else np.nan,
                         van_drones_served=vd[kbest]["covered"] if kbest else 0,
                         break_even_fee_vs_van=round(v["cost_per_delivery"] - nonfee, 2),
                         cheaper_than_van=b.cost_per_delivery < v["cost_per_delivery"]))
        print(county, chain, len(ids), b.cost_per_delivery, v["cost_per_delivery"], flush=True)
res = pd.DataFrame(rows)
res.to_csv(OUT / "same_coverage.csv", index=False)
pd.set_option("display.width", 220)
print(res.to_string(index=False))
