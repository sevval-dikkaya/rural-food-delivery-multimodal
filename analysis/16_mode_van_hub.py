"""Step 16 - Delivery Vans + Parcel Hub (volunteering + self pick-up).

Pickup points: volunteer-run community sites (OpenStreetMap: places of worship, fire stations, post offices,
libraries, community centres, town halls, social facilities) and the known food pantries (modes_common.pickup_sites).
Self-pickup rule [A]: a household without a vehicle collects its box if a pickup point is within 1 road mile; a
household with a vehicle if one is within 10 road miles. The block-group share of households without a vehicle gives
each household an expected pickup probability (0..1); coverage is the expected number of households.
Greedy site choice: open the site that adds the most expected households, while a site adds >= 10.

The van carries the boxes in bulk from the hub (Excel loading time per box) to the open sites (5 min stop + Excel
handling time per box) on greedy nearest-site loops, as many loops as fit in the T-hour day; payload / 5 lb boxes
per loop. Costs: van capital (time, miles) + fuel + one driver per van for the shift. Pickup sites are existing
buildings run by volunteers (Capital_h = Labor_h = 0, as in the group framework). The households' own trips are not
costed (group decision); the average distance they travel is reported.
"""
import time

import numpy as np
import pandas as pd

from modes_common import (COMMON, COUNTIES, OUT, PICKUP, VAN, RoadNet, greedy_sites, hub, houses, pickup_sites,
                          road_miles, self_pickup, to_xy)

T = COMMON["T_h"] * 60
LOAD = VAN["load_s_per_box"] / 60
CAP = int(VAN["payload_lb"] // COMMON["W_lb"])


def bulk_van_days(Tm, Dm, demand):
    """Greedy van days delivering boxes in bulk. Tm, Dm: (1+S)x(1+S), index 0 = hub. demand: {site: boxes}."""
    rem = {s: int(b) for s, b in demand.items() if b > 0}
    days = []
    while rem:
        tt, dd, boxes_day, loops, stops = 0.0, 0.0, 0, 0, 0
        while rem:
            # start a loop at the hub: the van takes what it can carry; loading time is added as boxes are assigned
            cur, load, carried, plan = 0, 0, 0, []
            t_loop = tt
            while carried < CAP and rem:
                best = None
                for s, b in rem.items():
                    # boxes that still fit in the day: hub loading + unloading at the site take LOAD each
                    room = (T - t_loop - Tm[cur, s] - PICKUP["site_setup_min"] - Tm[s, 0]) / (2 * LOAD)
                    if room >= 1 and (best is None or Tm[cur, s] < Tm[cur, best]):
                        best, n_best = s, int(min(b, CAP - carried, room))
                if best is None:
                    break
                n = n_best
                t_loop += LOAD * n + Tm[cur, best] + PICKUP["site_setup_min"] + LOAD * n
                dd += Dm[cur, best]
                carried += n
                rem[best] -= n
                if not rem[best]:
                    del rem[best]
                cur = best
                stops += 1
            if not carried:
                break
            t_loop += Tm[cur, 0]
            dd += Dm[cur, 0]
            tt, boxes_day, loops = t_loop, boxes_day + carried, loops + 1
        assert boxes_day, "a pickup site cannot be supplied within one day"
        days.append(dict(t_h=tt / 60, d_mi=dd, boxes=boxes_day, loops=loops, stops=stops))
    return pd.DataFrame(days)


def run(county):
    h = houses(county)
    p = h.bg_share_no_vehicle.fillna(h.bg_share_no_vehicle.mean()).to_numpy()
    hxy = to_xy(h.lon, h.lat)
    net = RoadNet(county)
    sites = pickup_sites(county)
    sxy = to_xy(sites.lon, sites.lat)
    D = road_miles(net, sxy, hxy)                                      # sites x households
    chosen = greedy_sites(D, p)
    Dc = D[chosen]
    q = self_pickup(Dc, p)                                             # expected pickup per household
    near = np.argmin(Dc, axis=0)
    demand = pd.Series(q).groupby(near).sum().round().astype(int)
    hb = hub(county)
    pts = np.vstack([to_xy([hb.lon], [hb.lat]), sxy[chosen]])
    node, emi, emin = net.snap(pts)
    un, inv = np.unique(node, return_inverse=True)
    Dn, Tn = net.matrices(un)
    Dm = Dn[np.ix_(inv, inv)] + emi[:, None] + emi[None, :]
    Tm = Tn[np.ix_(inv, inv)] + emin[:, None] + emin[None, :]
    np.fill_diagonal(Dm, 0)
    np.fill_diagonal(Tm, 0)
    days = bulk_van_days(Tm, Dm, {int(s) + 1: b for s, b in demand.items()})
    N = int(days.boxes.sum())
    vans = len(days)
    cap = (days.t_h * VAN["price"] / VAN["engine_h"] + days.d_mi * VAN["maint_usd_mi"]).sum()
    fuel = (days.d_mi * VAN["fuel_usd_gal"] / VAN["mpg"]).sum()
    lab = vans * VAN["wage_driver"] * COMMON["T_h"]
    tot = cap + fuel + lab
    co2 = days.d_mi.sum() * COMMON["g_gasoline"] / VAN["mpg"]
    m = Dc.min(axis=0)
    walk_cov = (m <= PICKUP["walk_mi"])
    row = dict(county=county, mode="Van + Parcel Hub", variant="Van", staffing="driver + volunteers", pool=len(h),
               sites_open=len(chosen), covered=round(float(q.sum()), 0), coverage_pct=round(100 * q.mean(), 1),
               zero_vehicle_reach_pct=round(100 * (p * walk_cov).sum() / p.sum(), 3),   # 3 decimals: reports round it once
               vehicle_reach_pct=round(100 * ((1 - p) * (m <= PICKUP["drive_mi"])).sum() / (1 - p).sum(), 1),
               vehicles=vans, operators=vans, served_per_vehicle_day=round(N / vans, 1),
               loops_per_van=round(days.loops.mean(), 1), van_mi_per_delivery=round(days.d_mi.sum() / N, 3),
               household_mi_to_pickup=round(float((m * q).sum() / q.sum()), 2),
               cost_per_delivery=round(tot / N, 2), cost_van=round((cap + fuel) / N, 2), cost_labor=round(lab / N, 2),
               total_cost_day=round(tot, 0), co2_kg_day=round(co2 / 1000, 1), g_co2_per_delivery=round(co2 / N, 0),
               veh_mi_per_delivery=round(days.d_mi.sum() / N, 3),
               veh_min_per_delivery=round(days.t_h.sum() * 60 / N, 2))
    ph = pd.DataFrame({"house_id": h.house_id, "county": county, "pickup_prob": q.round(3),
                       "site": sites.name.values[chosen][near], "road_mi_to_site": m.round(2)})
    st = sites.iloc[chosen].assign(county=county, boxes=[int(demand.get(i, 0)) for i in range(len(chosen))])
    return row, ph, st


if __name__ == "__main__":
    rows, ph, st = [], [], []
    for county in COUNTIES:
        t0 = time.time()
        r, a, b = run(county)
        rows.append(r)
        ph.append(a)
        st.append(b)
        print(f"{county}: {time.time() - t0:.0f} s")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "van_hub.csv", index=False)
    pd.concat(ph).to_csv(OUT / "van_hub_houses.csv", index=False)
    pd.concat(st).to_csv(OUT / "van_hub_sites.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.drop(columns=["mode", "staffing", "variant"]).to_string(index=False))
