"""Step 19 - Rural Bus + local on-ground delivery robots (pods based at bus stops).

Boxes ride the bus (real weekday timetable, trips leaving the hub in the delivery window, 06:00-22:00, BUS['spare_boxes_per_trip'] boxes per
trip) to robot stations at bus stops. At the station a worker loads each box into a pod (group framework hand-off:
Excel handling time x hub operator wage). Pods (Excel 'Pod (Clevon 1 / Nuro R3 class)', Base column) drive on the
road network to the households and come back.

Stations: greedy set cover over the stops these trips reach, by road distance <= rho (cheapest of 3, 5 and 10 mi
among those within 0.2 points of the highest coverage, as in step 15); each household goes to its nearest station.
Pod trips: greedy multi-drop (start with the farthest household of the station, then the nearest), up to
ROBOT['boxes'] boxes, <= range; time = miles / top speed + 2 min per household; recharging adds 1 min per mile.
Pods can only leave after the bus that brings their boxes arrives (release time); pods per station = the smallest
fleet that finishes every trip by the end of the window with list scheduling. Boxes no bus can bring in the day, or that arrive too
late for a trip to end by the end of the window, are not served (capacity-limited).
Costs: fee per box; hand-off; pod capital (hours x price / lifetime hours) + maintenance + electricity; remote
supervision ceil(pods / 5) for the shift (Excel ratio and wage).
"""
import math
import time

import numpy as np
import pandas as pd

from modes_common import (BUS, COMMON, COUNTIES, OUT, REMOTE, ROBOT, RoadNet, bus_allocate, bus_trips, houses,
                          road_miles, to_xy)

RHOS = (3.0, 5.0, 10.0)
W1 = BUS["window"][1]


def prepare(county):
    h = houses(county)
    trips, stops = bus_trips(county)
    sids = sorted({s for t in trips for s, _ in t["stops"]})
    net = RoadNet(county)
    hxy = to_xy(h.lon, h.lat)
    D = road_miles(net, to_xy(stops.loc[sids, "lon"], stops.loc[sids, "lat"]), hxy) if sids else np.zeros((0, len(h)))
    return dict(county=county, h=h, trips=trips, stops=stops, sids=sids, net=net, hxy=hxy, D=D, HH={})


def pod_trips(P, members, d_st):
    """Greedy multi-drop pod trips from one station. members: household indices; d_st: road miles station->member."""
    key = tuple(members)
    if key not in P["HH"]:
        node, emi, _ = P["net"].snap(P["hxy"][members])
        un, inv = np.unique(node, return_inverse=True)
        Dn, _ = P["net"].matrices(un)
        M = Dn[np.ix_(inv, inv)] + emi[:, None] + emi[None, :]
        np.fill_diagonal(M, 0)
        P["HH"][key] = M
    M = P["HH"][key]
    left = np.ones(len(members), bool)
    out = []
    while left.any():
        c = np.flatnonzero(left)
        cur = c[np.argmax(d_st[c])]
        seq, L = [cur], d_st[cur]
        left[cur] = False
        while len(seq) < ROBOT["boxes"]:
            c = np.flatnonzero(left)
            if not len(c):
                break
            ok = L + M[cur, c] + d_st[c] <= ROBOT["range_mi"]
            if not ok.any():
                break
            k = c[ok][np.argmin(M[cur, c[ok]])]
            L += M[cur, k]
            seq.append(k)
            left[k] = False
            cur = k
        L += d_st[cur]
        out.append((len(seq), L, [members[q] for q in seq]))
    return out


def evaluate(P, rho, spare=None, fee=None):
    fee = BUS["fee"] if fee is None else fee
    h, D, sids = P["h"], P["D"], P["sids"]
    pool = len(h)
    base = dict(county=P["county"], mode="Bus + robots", variant="Pod", staffing=f"1 remote : {REMOTE['veh_per_remote']:g} pods",
                robot_radius_mi=rho, pool=pool, trips_in_window=len(P["trips"]), stops_reached=len(sids))
    if not len(sids):
        return dict(base, covered=0, coverage_pct=0.0), None
    A = D <= rho
    unc = np.ones(pool, bool)
    chosen = []
    while True:
        gain = (A & unc).sum(axis=1)
        j = int(np.argmax(gain))
        if gain[j] == 0:
            break
        chosen.append(j)
        unc &= ~A[j]
    chosen = np.array(chosen, int)
    Dc = np.where(A[chosen], D[chosen], np.inf)
    reach = np.isfinite(Dc).any(axis=0)
    near = np.where(reach, np.argmin(Dc, axis=0), -1)
    demand = {sids[chosen[i]]: int((near == i).sum()) for i in range(len(chosen))}
    got, first, per_trip, batches = bus_allocate(P["trips"], demand, spare)
    served = np.zeros(pool, bool)
    tr_n, tr_L, pods = [], [], 0
    for i, c in enumerate(chosen):
        s = sids[c]
        if not got.get(s, 0):
            continue
        mem = np.flatnonzero(near == i)
        mem = mem[np.argsort(D[c, mem])]                    # boxes go to the nearest households, earliest first
        jobs, k0 = [], 0
        for t_arr, nb in batches[s]:                         # pods can only leave after the bus brings the boxes
            part = mem[k0:k0 + nb]
            k0 += nb
            for n_, L_, hs in pod_trips(P, part, D[c, part]):
                dur = L_ / ROBOT["mph"] * 60 + ROBOT["stop_min"] * n_ + ROBOT["charge_min_per_mi"] * L_
                jobs.append((t_arr, dur, n_, L_, hs))
        # list scheduling with release times; smallest fleet that finishes every job by W1
        jobs = [j for j in jobs if j[0] + j[1] <= W1]        # a trip that cannot end by W1 is not made
        jobs.sort(key=lambda j: (j[0], -j[1]))
        for npods in range(1, len(jobs) + 1):
            free = [0.0] * npods
            ok = True
            for rel, dur, *_ in jobs:
                q = int(np.argmin(free))
                start = max(free[q], rel)
                if start + dur > W1:
                    ok = False
                    break
                free[q] = start + dur
            if ok:
                break
        pods += npods if jobs else 0
        for _, _, n_, L_, hs in jobs:
            tr_n.append(n_)
            tr_L.append(L_)
            served[hs] = True
    N = int(served.sum())
    if not N:
        return dict(base, covered=0, coverage_pct=0.0, reachable=int(reach.sum())), None
    n_all, L_all = np.array(tr_n), np.array(tr_L)
    hours = (L_all / ROBOT["mph"] + ROBOT["stop_min"] * n_all / 60).sum()
    ops = math.ceil(pods / REMOTE["veh_per_remote"])
    kwh = ROBOT["kwh_mi"] * L_all.sum()
    cost = dict(fee=fee * N, handoff=N * ROBOT["handoff_s"] / 3600 * ROBOT["wage_handoff"],
                robot=hours * ROBOT["price"] / ROBOT["life_h"] + L_all.sum() * ROBOT["maint_usd_mi"]
                + kwh * COMMON["elec_usd_kwh"],
                labor=ops * REMOTE["wage"] * COMMON["T_h"])
    tot = sum(cost.values())
    row = dict(base, stations=int(sum(1 for c in chosen if got.get(sids[c], 0))), reachable=int(reach.sum()),
               reachable_pct=round(100 * reach.mean(), 1), covered=N, coverage_pct=round(100 * N / pool, 1),
               trips_used=int((per_trip > 0).sum()), vehicles=pods, operators=ops,
               served_per_vehicle_day=round(N / pods, 1), pod_trips=len(n_all),
               robot_mi_per_delivery=round(L_all.sum() / N, 2),
               cost_per_delivery=round(tot / N, 2), cost_fee=round(cost["fee"] / N, 2),
               cost_robot=round((cost["robot"] + cost["handoff"]) / N, 2), cost_labor=round(cost["labor"] / N, 2),
               total_cost_day=round(tot, 0), co2_kg_day=round(kwh * COMMON["g_grid"] / 1000, 1),
               g_co2_per_delivery=round(kwh * COMMON["g_grid"] / N, 0), fee_revenue_day=round(fee * N, 0),
               veh_mi_per_delivery=round(L_all.sum() / N, 3), veh_min_per_delivery=round(hours * 60 / N, 2))
    ph = pd.DataFrame({"house_id": h.house_id, "county": P["county"],
                       "status": np.where(served, "served", np.where(reach, "reachable, not served", "not reachable"))})
    return row, ph


if __name__ == "__main__":
    rows, per_house, sens = [], [], []
    for county in COUNTIES:
        t0 = time.time()
        P = prepare(county)
        runs = []
        for rho in RHOS:
            r, ph = evaluate(P, rho)
            sens.append(r)
            runs.append((r, ph))
            for spare in (10, 40):
                sens.append(evaluate(P, rho, spare)[0] | dict(spare_boxes_per_trip=spare))
        top = max(r["coverage_pct"] for r, _ in runs)
        ok = [x for x in runs if x[0]["coverage_pct"] >= top - 0.2 and x[0].get("cost_per_delivery") is not None]
        best = min(ok, key=lambda x: x[0]["cost_per_delivery"]) if ok else runs[0]
        rows.append(best[0])
        if best[1] is not None:
            per_house.append(best[1])
        print(f"{county}: {time.time() - t0:.0f} s")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "bus_robots.csv", index=False)
    if per_house:
        pd.concat(per_house).to_csv(OUT / "bus_robots_houses.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "bus_robots_sensitivity.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.drop(columns=["mode", "staffing", "variant"]).to_string(index=False))
