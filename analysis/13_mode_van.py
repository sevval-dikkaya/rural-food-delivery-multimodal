"""Step 13 - Delivery Van baseline (from the county hub, driveway drop).

Routing: greedy nearest-neighbour tours on the county road network (TIGER 2024, travel time by road class,
modes_common.SPEED_MPH). Each van starts at the hub, loads its boxes (Excel handling time per box), then keeps
driving to the nearest unserved household (by travel time) that still lets it get back to the hub within the
T-hour day; a stop takes VAN['stop_min']. The tour ends when no household fits or the payload (payload / 5 lb) is
full. Option c: tours are repeated until every household is served; one tour = one van for the day.

Per tour (group member's equations, Base column of the cost Excel):
  Capital = t_m * Price_van / EngineHours + d_m * c_maintenance       (autonomous: Price_van + autonomy kit)
  Labor   = driver paid for the full T-hour shift                      (autonomous: whole remote supervisors,
                                                                         ceil(vans / 5), for the shift)
  Fuel    = d_m * Price_gasoline / mpg,     Carbon = d_m * g_gasoline / mpg
each divided by the households served on the tour. Hub costs (space, staff) are common to all hub-based pairs and
left out, as in step 12.
"""
import time

import numpy as np
import pandas as pd

from modes_common import COMMON, COUNTIES, OUT, REMOTE, VAN, RoadNet, hub, houses, to_xy

T = COMMON["T_h"] * 60
N_MAX = int(VAN["payload_lb"] // COMMON["W_lb"])
LOAD = VAN["load_s_per_box"] / 60


def van_matrices(county, h):
    """Road miles and minutes between the hub (row 0) and the households h (rows 1..n), point to point."""
    t0 = time.time()
    net = RoadNet(county)
    hb = hub(county)
    xy = np.vstack([to_xy([hb.lon], [hb.lat]), to_xy(h.lon, h.lat)])      # row 0 = hub
    node, ext_mi, ext_min = net.snap(xy)
    un, inv = np.unique(node, return_inverse=True)
    D, Tm = net.matrices(un)
    D = D[np.ix_(inv, inv)] + ext_mi[:, None] + ext_mi[None, :]            # miles, point to point
    Tm = Tm[np.ix_(inv, inv)] + ext_min[:, None] + ext_min[None, :]        # minutes
    np.fill_diagonal(D, 0)
    np.fill_diagonal(Tm, 0)
    assert np.isfinite(Tm).all(), "unreachable household"
    print(f"{county}: network + matrices {time.time() - t0:.0f} s")
    return D, Tm


def greedy_tours(county, h, D, Tm):
    """Greedy nearest-neighbour van tours over h; D, Tm from van_matrices (row 0 = hub, then h in order)."""
    n = len(h)
    left = np.ones(n + 1, bool)
    left[0] = False
    tours, order = [], np.full(n, -1)
    while left.any():
        cur, tt, dd, seq = 0, 0.0, 0.0, []
        while len(seq) < N_MAX:
            cand = np.flatnonzero(left)
            if not len(cand):
                break
            # time if j is added next, including its box loading at the hub and the drive back
            need = tt + Tm[cur, cand] + VAN["stop_min"] + LOAD + Tm[cand, 0]
            ok = cand[need <= T]
            if not len(ok):
                break
            j = ok[np.argmin(Tm[cur, ok])]
            tt += Tm[cur, j] + VAN["stop_min"] + LOAD
            dd += D[cur, j]
            seq.append(j)
            left[j] = False
            cur = j
        assert seq, "a household cannot be reached within T"
        tt += Tm[cur, 0]
        dd += D[cur, 0]
        for k, j in enumerate(seq):
            order[j - 1] = k
        tours.append(dict(county=county, tour=len(tours), n=len(seq), t_h=tt / 60, d_mi=dd,
                          first=seq[0] - 1, houses=[h.house_id.iloc[j - 1] for j in seq]))
    return pd.DataFrame(tours, columns=["county", "tour", "n", "t_h", "d_mi", "first", "houses"])


def tours_for(county, keep=None):
    """Greedy van tours; keep = optional list of house_ids to serve (default: all households)."""
    t0 = time.time()
    h = houses(county)
    if keep is not None:
        h = h[h.house_id.isin(set(keep))].reset_index(drop=True)
    D, Tm = van_matrices(county, h)
    tr = greedy_tours(county, h, D, Tm)
    print(f"{county}: {len(tr)} tours, {time.time() - t0:.0f} s")
    return h, tr


def cost_rows(county, h, tr, pool=None):
    rows = []
    for staffing in ("driver", "autonomous"):
        price = VAN["price"] + (VAN["autonomy_kit"] if staffing == "autonomous" else 0)
        n_ops = len(tr) if staffing == "driver" else int(np.ceil(len(tr) / REMOTE["veh_per_remote"]))
        wage = VAN["wage_driver"] if staffing == "driver" else REMOTE["wage"]
        cap = tr.t_h * price / VAN["engine_h"] + tr.d_mi * VAN["maint_usd_mi"]
        lab = pd.Series(n_ops * wage * COMMON["T_h"] / len(tr), index=tr.index)   # whole staff, full shift
        fuel = tr.d_mi * VAN["fuel_usd_gal"] / VAN["mpg"]
        co2 = tr.d_mi * COMMON["g_gasoline"] / VAN["mpg"]
        tot = cap + lab + fuel
        N = tr.n.sum()
        pool = pool or len(h)
        rows.append(dict(
            county=county, mode="Van (baseline)", variant=VAN["label"], staffing=staffing, pool=pool, covered=int(N),
            coverage_pct=round(100 * N / pool, 1), vehicles=len(tr),
            operators=n_ops,
            served_per_vehicle_day=round(N / len(tr), 1), mean_tour_mi=round(tr.d_mi.mean(), 1),
            mean_tour_h=round(tr.t_h.mean(), 2), mi_per_delivery=round(tr.d_mi.sum() / N, 2),
            cost_per_delivery=round(tot.sum() / N, 2), cost_capital=round(cap.sum() / N, 2),
            cost_labor=round(lab.sum() / N, 2), cost_fuel=round(fuel.sum() / N, 2),
            total_cost_day=round(tot.sum(), 0), co2_kg_day=round(co2.sum() / 1000, 1),
            g_co2_per_delivery=round(co2.sum() / N, 0), veh_mi_per_delivery=round(tr.d_mi.sum() / N, 3),
            veh_min_per_delivery=round(tr.t_h.sum() * 60 / N, 2)))
    return rows


if __name__ == "__main__":
    rows, tour_tabs = [], []
    for county in COUNTIES:
        h, tr = tours_for(county)
        tour_tabs.append(tr.drop(columns=["houses", "first"]))
        hid = pd.DataFrame([(t, k, x) for t, hs in zip(tr.tour, tr.houses) for k, x in enumerate(hs)],
                           columns=["tour", "seq", "house_id"])
        hid.assign(county=county).to_csv(OUT / f"van_houses_{county}.csv", index=False)
        rows += cost_rows(county, h, tr)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "van.csv", index=False)
    pd.concat(tour_tabs).round(3).to_csv(OUT / "van_tours.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.drop(columns=["mode", "variant"]).to_string(index=False))
