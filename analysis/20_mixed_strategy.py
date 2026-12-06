"""Step 20 - Mixed strategies per county (suggested approach).

Drones from the hub serve the households they reach (multi-drop, 1 remote operator : 5 drones, step 12); the rest
are served by the Van baseline (step 13) or by Van + drones (step 15, LOW class, its default radius rule).
For every drone class the mix is costed; the cheapest mix per county is the suggested approach. Costs add the daily
totals of the two parts (each with its own fleet and staff); cost per delivery = total / households served.
"""
import importlib.util
from pathlib import Path

import pandas as pd

from modes_common import BUS_MIXES, COUNTIES, DRONES, OUT, STAFF_DRONE_REP

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


van = load("13_mode_van")
vd = load("15_mode_van_drones")
dh = pd.read_csv(OUT / "drone_hub.csv")
dh = dh[dh.staffing == STAFF_DRONE_REP]
dh_h = pd.read_csv(OUT / "drone_hub_houses.csv")
VD_CLS = "LOW"

rows, mh = [], []
for county in COUNTIES:
    pool = int(dh[dh.county == county].pool.iloc[0])
    for cls in DRONES:
        d = dh[(dh.county == county) & (dh.variant == cls)].iloc[0]
        hh = dh_h[(dh_h.county == county) & (dh_h.variant == cls)]
        rest = hh[~hh.covered].house_id.tolist()
        # rest by van
        h, tr = van.tours_for(county, keep=rest)
        v = [r for r in van.cost_rows(county, h, tr) if r["staffing"] == "driver"][0]
        # rest by van + drones (LOW, radius rule as in step 15)
        P = vd.prepare(county, keep=rest)
        runs = [vd.evaluate(P, VD_CLS, rho) for rho in vd.RHOS]
        top = max(r["covered"] for r, _ in runs)
        w, w_h = min(((r, ph) for r, ph in runs if r["covered"] >= top - 0.002 * pool),
                     key=lambda x: x[0]["cost_per_delivery"])
        drone_ids = set(hh[hh.covered].house_id)
        for second, served2 in (("Van", set(rest)), ("Van + drones LOW", set(w_h[w_h.covered].house_id))):
            mh.append(pd.DataFrame({"county": county, "mix": f"Drone from hub {cls} + {second}",
                                    "house_id": hh.house_id.values,
                                    "served_by": ["drone" if i in drone_ids else "second" if i in served2 else "none"
                                                  for i in hh.house_id]}))
        for second, r2 in (("Van", v), ("Van + drones LOW", w)):
            N = d.covered + r2["covered"]
            tot = d.total_cost_day + r2["total_cost_day"]
            rows.append(dict(county=county, mix=f"Drone from hub {cls} + {second}", first="Drone from hub",
                             drone_class=cls, second=second,
                             pool=pool, drone_served=int(d.covered), second_served=int(r2["covered"]), covered=int(N),
                             coverage_pct=round(100 * N / pool, 1), drones=int(d.vehicles),
                             second_vehicles=int(r2["vehicles"]), total_cost_day=round(tot, 0),
                             cost_per_delivery=round(tot / N, 2),
                             co2_kg_day=round(d.co2_kg_day + r2["co2_kg_day"], 1),
                             g_co2_per_delivery=round(1000 * (d.co2_kg_day + r2["co2_kg_day"]) / N, 0)))
        print(county, cls, "done")
    if BUS_MIXES:
        # bus chains serve the households they reach in the day; vans serve every other household
        bd, bdh = pd.read_csv(OUT / "bus_drones.csv"), pd.read_csv(OUT / "bus_drones_houses.csv")
        br, brh = pd.read_csv(OUT / "bus_robots.csv"), pd.read_csv(OUT / "bus_robots_houses.csv")
        hids = dh_h[(dh_h.county == county)].house_id.drop_duplicates()
        parts = [("Bus + drones", k, bd[(bd.county == county) & (bd.variant == k)].iloc[0],
                  bdh[(bdh.county == county) & (bdh.variant == k) & (bdh.status == "served")].house_id)
                 for k in sorted(bd[bd.county == county].variant.unique())]
        parts.append(("Bus + robots", "Pod", br[br.county == county].iloc[0],
                      brh[(brh.county == county) & (brh.status == "served")].house_id))
        for first, k, b, ids in parts:
            ids = set(ids)
            rest = [i for i in hids if i not in ids]
            h, tr = van.tours_for(county, keep=rest)
            v = [r for r in van.cost_rows(county, h, tr) if r["staffing"] == "driver"][0]
            name = f"{first} {k} + Van" if first == "Bus + drones" else f"{first} + Van"
            mh.append(pd.DataFrame({"county": county, "mix": name, "house_id": hids.values,
                                    "served_by": ["drone" if i in ids else "second" for i in hids]}))
            N = len(ids) + v["covered"]
            tot = b.total_cost_day + v["total_cost_day"]
            rows.append(dict(county=county, mix=name, first=first, drone_class=k, second="Van", pool=pool,
                             drone_served=len(ids), second_served=int(v["covered"]), covered=int(N),
                             coverage_pct=round(100 * N / pool, 1), drones=int(b.vehicles),
                             second_vehicles=int(v["vehicles"]), total_cost_day=round(tot, 0),
                             cost_per_delivery=round(tot / N, 2), co2_kg_day=round(b.co2_kg_day + v["co2_kg_day"], 1),
                             g_co2_per_delivery=round(1000 * (b.co2_kg_day + v["co2_kg_day"]) / N, 0)))
            print(county, name, "done")
res = pd.DataFrame(rows)
res["suggested"] = res.groupby("county").cost_per_delivery.transform("min") == res.cost_per_delivery
res.to_csv(OUT / "mixed.csv", index=False)
pd.concat(mh).to_csv(OUT / "mixed_houses.csv", index=False)
pd.set_option("display.width", 220)
print(res.to_string(index=False))
