"""Step 15 - Delivery Vans + local delivery drones (the van is a mobile launch point).

1. Launch points. Candidates = a 1-mi grid over the county, snapped to the nearest node of the hub-connected road
   network (nodes inside restricted land are dropped). Only launch point -> household pairs whose straight flight leg
   avoids restricted land count. Greedy set cover: repeatedly pick the candidate with the most not-yet-covered
   households within the launch radius rho until no candidate adds any; each household then goes to the nearest
   chosen point. rho is chosen per county and class among 1, 2, 3 mi and R = R_spec / 2 (the drone's full service
   radius): the cheapest of those that reach the highest coverage (within 0.2 points). Households inside restricted
   land are not covered (a van can drive into pockets enclosed by it, so those are not excluded).
2. Drone flights at each launch point: the same greedy multi-drop rule as step 12 (LOW 1, MID 2, HIGH 13 boxes).
3. Van days (greedy, as in step 13): a van leaves the hub with boxes and k drones, drives to the nearest launch point
   that still has flights, parks (setup time), and its k drones fly that point's remaining flights in parallel
   (longest first, each to the drone that is free first) as long as the van can still get back to the hub within T.
   Before every flight the driver loads the boxes and swaps the battery (t_turn), one drone at a time, so one driver
   can launch at most 60 / t_turn flights per hour. Then it drives to the next launch point. Loading at the hub: Excel handling time per box.
   A busy launch point can be shared by several van days. Repeat until every flight is flown (option c).

Costs per van day: van capital (time and miles) + fuel; one driver paid for the full T-hour shift, who also loads and
launches the drones (labor counted once); drone capital (flight hours x price / lifetime hours) + electricity.
Hub costs are left out, as in steps 12-13. No autonomous variant: someone on the van loads the drones.
"""
import time

import numpy as np
import pandas as pd
import shapely
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from modes_common import (COMMON, COUNTIES, DRONE, DRONES, MI, OUT, VAN, VAN_DRONE, RoadNet, county_polygon, flights,
                          hub, houses, restricted_land, to_xy)

T = COMMON["T_h"] * 60
LOAD = VAN["load_s_per_box"] / 60
BOX_CAP = int(VAN["payload_lb"] // COMMON["W_lb"])


def candidates(net, county, restricted):
    poly = county_polygon(county)
    x0, y0, x1, y1 = poly.bounds
    step = VAN_DRONE["grid_mi"] * MI
    gx, gy = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(y0, y1, step) + step / 2)
    pts = np.c_[gx.ravel(), gy.ravel()]
    pts = pts[shapely.contains_xy(poly, pts[:, 0], pts[:, 1])]
    ok = np.flatnonzero(net.node_ok)
    _, i = cKDTree(net.node_xy[ok]).query(pts)
    nodes = np.unique(ok[i])
    xy = net.node_xy[nodes]
    keep = ~shapely.contains_xy(restricted, xy[:, 0], xy[:, 1])
    return nodes[keep], xy[keep]


def clear_pairs(cand_xy, hxy, rho_mi, restricted):
    """(candidate, household, miles) for every pair within rho whose straight leg avoids restricted land."""
    lists = cKDTree(hxy).query_ball_point(cand_xy, r=rho_mi * MI)
    ci = np.repeat(np.arange(len(cand_xy)), [len(x) for x in lists])
    hi = np.concatenate([np.asarray(x, int) for x in lists])
    ok = np.ones(len(ci), bool)
    for s0 in range(0, len(ci), 500_000):
        sl = slice(s0, s0 + 500_000)
        legs = shapely.linestrings(np.stack([cand_xy[ci[sl]], hxy[hi[sl]]], axis=1))
        ok[sl] = ~shapely.intersects(legs, restricted)
    ci, hi = ci[ok], hi[ok]
    return ci, hi, np.hypot(*(cand_xy[ci] - hxy[hi]).T) / MI


def launch_points(pairs, n_cand, n_h, rho_mi):
    """Greedy set cover on the clear pairs within rho; each household goes to the nearest chosen point."""
    ci, hi, dm = pairs
    m = dm <= rho_mi + 1e-9
    A = csr_matrix((np.ones(m.sum()), (ci[m], hi[m])), shape=(n_cand, n_h))
    unc = np.ones(n_h)
    chosen = []
    while True:
        gain = A @ unc
        j = int(np.argmax(gain))
        if gain[j] == 0:
            break
        chosen.append(j)
        unc[A.indices[A.indptr[j]:A.indptr[j + 1]]] = 0
    chosen = np.array(chosen, int)
    pos = np.full(n_cand, -1)
    pos[chosen] = np.arange(len(chosen))
    D = np.full((n_h, len(chosen)), np.inf)
    sel = m & (pos[ci] >= 0)
    D[hi[sel], pos[ci[sel]]] = dm[sel]
    assign = np.where(np.isfinite(D).any(axis=1), np.argmin(D, axis=1), -1)
    return chosen, assign, D


def van_days(Tm, Dm, todo, k):
    """Greedy van days. Tm, Dm: (1+P)x(1+P) minutes / miles, index 0 = hub. todo: {p: [(t, n, E, L), ...]}."""
    rem = {p: sorted(f, key=lambda x: -x[0]) for p, f in todo.items() if f}
    days = []
    while rem:
        cur, tt, load, boxes, dd, stops, fl_done = 0, 0.0, 0.0, 0, 0.0, 0, []
        while True:
            best = None
            for p, f in rem.items():
                t_min, n_min = f[-1][0], f[-1][1]
                need = (tt + Tm[cur, p] + VAN_DRONE["setup_min"] + DRONE["t_turn_min"] + t_min + Tm[p, 0] + load
                        + LOAD * n_min)
                if need <= T and boxes + n_min <= BOX_CAP and (best is None or Tm[cur, p] < Tm[cur, best]):
                    best = p
            if best is None:
                break
            p = best
            dd += Dm[cur, p]
            t0 = tt + Tm[cur, p] + VAN_DRONE["setup_min"]
            # one driver: before every flight he loads the boxes and swaps the battery (t_turn), one drone at a time
            avail, drv, end, keep = [t0] * k, t0, t0, []
            for f in rem[p]:
                i = int(np.argmin(avail))
                launch = max(avail[i], drv) + DRONE["t_turn_min"]
                fin = launch + f[0]
                if max(end, fin) + Tm[p, 0] + load + LOAD * f[1] <= T and boxes + f[1] <= BOX_CAP:
                    drv, avail[i] = launch, fin
                    end = max(end, fin)
                    load += LOAD * f[1]
                    boxes += f[1]
                    fl_done.append(f)
                else:
                    keep.append(f)
            assert len(keep) < len(rem[p])
            rem[p] = keep
            if not keep:
                del rem[p]
            tt, cur, stops = end, p, stops + 1
        assert stops, "a launch point cannot be served within one day"
        tt += Tm[cur, 0] + load
        dd += Dm[cur, 0]
        days.append(dict(t_h=tt / 60, d_mi=dd, stops=stops, boxes=boxes, flights=len(fl_done),
                         drone_min=sum(f[0] for f in fl_done), E_kwh=sum(f[2] for f in fl_done),
                         drone_mi=sum(f[3] for f in fl_done)))
    return pd.DataFrame(days)


def prepare(county, keep=None):
    """keep = optional list of house_ids to serve (default: all households)."""
    h = houses(county)
    hxy = to_xy(h.lon, h.lat)
    blocked = h.in_restricted_land.to_numpy()        # pockets enclosed by restricted land can be reached by van
    if keep is not None:
        blocked = blocked | ~h.house_id.isin(set(keep)).to_numpy()
    net = RoadNet(county)
    restricted = restricted_land(county)
    cand_nodes, cand_xy = candidates(net, county, restricted)
    hb = hub(county)
    hub_node, hub_mi, hub_min = net.snap(to_xy([hb.lon], [hb.lat]))
    ok_idx = np.flatnonzero(~blocked)
    max_r = max(d["radius"] for d in DRONES.values())
    pairs = clear_pairs(cand_xy, hxy[ok_idx], max_r, restricted)
    return dict(county=county, h=h, hxy=hxy, net=net, cand_nodes=cand_nodes, cand_xy=cand_xy, hub_node=hub_node,
                hub_mi=hub_mi[0], hub_min=hub_min[0], ok_idx=ok_idx, pairs=pairs, Mcache={})


def evaluate(P, k_cls, rho=None, k=None):
    d = DRONES[k_cls]
    k = k or VAN_DRONE["drones_per_van"][k_cls]
    rho = min(rho or d["radius"], d["radius"])
    h, hxy, ok_idx = P["h"], P["hxy"], P["ok_idx"]
    boxes = int(d["w_max"] // COMMON["W_lb"])
    chosen, assign, Dist = launch_points(P["pairs"], len(P["cand_xy"]), len(ok_idx), rho)
    todo = {}
    for c in np.unique(assign[assign >= 0]):
        m = np.flatnonzero(assign == c)
        todo[c + 1] = [(L / d["v"] * 60 + DRONE["t_d_min"] * len(s_), len(s_), d["B_kwh"] * L / d["R_spec"], L)
                       for s_, L in flights(hxy[ok_idx][m], Dist[m, c], boxes, d["R_spec"])]
    # road times between the hub (index 0) and the chosen launch points
    nodes = np.r_[P["hub_node"], P["cand_nodes"][chosen]]
    un, inv = np.unique(nodes, return_inverse=True)
    Dn, Tn = P["net"].matrices(un)
    Dm, Tm = Dn[np.ix_(inv, inv)].astype(float), Tn[np.ix_(inv, inv)].astype(float)
    for M_, x in ((Dm, P["hub_mi"]), (Tm, P["hub_min"])):
        M_[0, 1:] += x
        M_[1:, 0] += x
    assert np.isfinite(Tm).all()
    days = van_days(Tm, Dm, todo, k)
    N, covered, vans = int(days.boxes.sum()), int((assign >= 0).sum()), len(days)
    assert N == covered and days.t_h.max() <= COMMON["T_h"] + 1e-6
    van_cap = (days.t_h * VAN["price"] / VAN["engine_h"] + days.d_mi * VAN["maint_usd_mi"]).sum()
    van_fuel = (days.d_mi * VAN["fuel_usd_gal"] / VAN["mpg"]).sum()
    labor = vans * VAN["wage_driver"] * COMMON["T_h"]
    dr_cap = days.drone_min.sum() / 60 * d["price"] / DRONE["H_life"]
    dr_fuel = days.E_kwh.sum() * COMMON["elec_usd_kwh"]
    co2 = days.d_mi.sum() * COMMON["g_gasoline"] / VAN["mpg"] + days.E_kwh.sum() * COMMON["g_grid"]
    tot = van_cap + van_fuel + labor + dr_cap + dr_fuel
    row = dict(
        county=P["county"], mode="Van + drones", variant=k_cls, staffing="driver", drones_per_van=k,
        launch_radius_mi=round(rho, 2), pool=len(h), covered=covered, coverage_pct=round(100 * covered / len(h), 1),
        not_covered=int(len(h) - covered), launch_points=int((np.bincount(assign[assign >= 0]) > 0).sum()),
        vehicles=vans, drones=vans * k, operators=vans, served_per_vehicle_day=round(N / vans, 1),
        stops_per_van=round(days.stops.mean(), 1), mean_van_day_h=round(days.t_h.mean(), 2),
        van_mi_per_delivery=round(days.d_mi.sum() / N, 2), drone_mi_per_delivery=round(days.drone_mi.sum() / N, 2),
        drops_per_flight=round(N / days.flights.sum(), 2),
        cost_per_delivery=round(tot / N, 2), cost_van=round((van_cap + van_fuel) / N, 2),
        cost_labor=round(labor / N, 2), cost_drone=round((dr_cap + dr_fuel) / N, 2),
        total_cost_day=round(tot, 0), co2_kg_day=round(co2 / 1000, 1), g_co2_per_delivery=round(co2 / N, 0),
        veh_mi_per_delivery=round((days.d_mi.sum() + days.drone_mi.sum()) / N, 3),
        veh_min_per_delivery=round((days.t_h.sum() * 60 + days.drone_min.sum()) / N, 2))
    a = np.full(len(h), -1)
    a[ok_idx] = np.where(assign >= 0, P["cand_nodes"][chosen][np.maximum(assign, 0)], -1)
    per_house = pd.DataFrame({"house_id": h.house_id, "county": P["county"], "variant": k_cls,
                              "launch_node": a, "covered": a >= 0})
    return row, per_house


RHOS = (1.0, 2.0, 3.0, None)          # None = the drone's full service radius R


if __name__ == "__main__":
    rows, per_house, sens = [], [], []
    for county in COUNTIES:
        t0 = time.time()
        P = prepare(county)
        for k_cls in DRONES:
            k0 = VAN_DRONE["drones_per_van"][k_cls]
            runs = []
            for rho in RHOS:
                for k in sorted({max(1, k0 - 2), k0, k0 + 2}):
                    r, ph = evaluate(P, k_cls, rho, k)
                    sens.append(r)
                    if k == k0:
                        runs.append((r, ph))
            # launch radius: the cheapest among those that reach (within 0.2 points) the highest coverage
            top = max(r["coverage_pct"] for r, _ in runs)
            best = min((x for x in runs if x[0]["coverage_pct"] >= top - 0.2), key=lambda x: x[0]["cost_per_delivery"])
            rows.append(best[0])
            per_house.append(best[1])
        print(f"{county}: {time.time() - t0:.0f} s")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "van_drones.csv", index=False)
    pd.concat(per_house).to_csv(OUT / "van_drones_houses.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "van_drones_sensitivity.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.drop(columns=["mode", "staffing", "pool"]).to_string(index=False))
    sv = pd.DataFrame(sens)
    print(sv.pivot_table(index=["county", "variant", "drones_per_van"], columns="launch_radius_mi",
                         values="cost_per_delivery").round(2).to_string())
