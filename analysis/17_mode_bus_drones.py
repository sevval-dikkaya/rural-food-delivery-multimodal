"""Step 17 - Rural Bus + local delivery drones (docks on the bus roof).

Uses the real weekday timetable (GTFS, modes_common.bus_trips): only bus trips that pass the county hub inside the
delivery window (BUS['window'], 06:00-22:00) can carry boxes and drones; they reach the stops after the hub on that trip.

Rules [D 2026-11-28]:
- Each equipped bus (GTFS block = one vehicle) has k roof docks (LOW, MID; HIGH does not fit), each with one drone.
  Docks swap batteries, so a drone is ready t_turn after it docks again.
- At a stop, a ready drone takes off with up to floor(payload / 5 lb) boxes, drops them one by one and flies to a
  LATER stop of the same trip to rejoin the bus if it gets there before the bus. If it cannot rejoin, it flies back
  to the launch stop and waits for the next time the same bus is at that stop (any of its trips in the window,
  layovers included, modes_common.bus_visits), if that comes within MAX_WAIT (30 min, [A]) of its return;
  otherwise it does not take that flight.
- A bus takes at most BUS['spare_boxes_per_trip'] boxes per trip (loaded at the hub).
- Drone legs from and to a stop must not cross restricted land; household-to-household legs are straight lines.
Greedy choice at each stop (the bus mode is limited by drone slots, so short flights first): among unserved
households whose nearest reachable stop is this one, the one with the shortest flight that still rejoins the bus;
if none, the same among other unserved households in reach; otherwise (wait rule) the nearest household of this
stop, if the bus passes this stop again. MID adds a second drop: the nearest unserved household that still allows
the rejoin (or the return).

Coverage: 'reachable' = within R of a stop reached by these trips with a clear leg; 'served' = actually delivered by
the simulated day (capacity-limited). Option c is reported as served households; the gap shows the limiting factor.
Costs per day: transit fee p per box (Excel), drone capital (flight hours) + electricity, dock capital (hours used),
remote operators ceil(drones / 5) for the shift. The bus's own fuel and driver are paid by the fee.
"""
import math
import time

import numpy as np
import pandas as pd

from modes_common import (BUS, BUS_DRONE, COMMON, COUNTIES, DRONE, DRONES, MI, OUT, REMOTE, bus_trips, bus_visits,
                          clear_pairs, houses, restricted_land, to_xy)

T_H = COMMON["T_h"]
MAX_WAIT = 30.0          # [A] a drone waits at a stop for its bus only if the bus passes again within 30 min
CLASSES = [k for k in DRONES if k in BUS_DRONE["docks_per_bus"]]


def prepare(county):
    h = houses(county)
    blocked = h.in_restricted_land.to_numpy()        # crossing is checked leg by leg (clear_pairs)
    ok_idx = np.flatnonzero(~blocked)
    hxy = to_xy(h.lon, h.lat)[ok_idx]
    trips, stops = bus_trips(county)
    sids = sorted({s for t in trips for s, _ in t["stops"]})
    sidx = {s: i for i, s in enumerate(sids)}
    sxy = to_xy(stops.loc[sids, "lon"], stops.loc[sids, "lat"]) if sids else np.zeros((0, 2))
    restricted = restricted_land(county)
    rmax = max(DRONES[k]["R_spec"] for k in CLASSES)
    dist = np.full((len(sids), len(ok_idx)), np.inf, np.float32)      # stop -> household miles, clear legs only
    if sids:
        ci, hi, dm = clear_pairs(sxy, hxy, rmax, restricted)
        dist[ci, hi] = dm
    return dict(county=county, h=h, ok_idx=ok_idx, hxy=hxy, trips=trips, sids=sids, sidx=sidx, sxy=sxy, dist=dist,
                visits=bus_visits(county))


def simulate(P, cls, k, spare):
    d = DRONES[cls]
    v, Rs, R = d["v"], d["R_spec"], d["radius"]
    nb = int(d["w_max"] // COMMON["W_lb"])
    td, tt = DRONE["t_d_min"], DRONE["t_turn_min"]
    dist, hxy = P["dist"], P["hxy"]
    nH = dist.shape[1]
    reach = dist <= R                                              # stop can serve household (out-and-back)
    reachable = reach.any(axis=0)
    near = np.where(reachable, np.argmin(np.where(reach, dist, np.inf), axis=0), -1)
    served = np.zeros(nH, bool)
    fl = []                                                        # flights: (minutes, miles, drops, kind, block)
    blocks = {}
    for t in P["trips"]:
        blocks.setdefault(t["block"], []).append(t)
    used_blocks, boxes_on_trip, waits_lost = set(), [], 0
    for b, trips in blocks.items():
        trips.sort(key=lambda x: x["t_hub"])
        # every time this bus is at a stop in the window (all its trips, before or after the hub, layovers)
        passes = {P["sidx"][s_]: tms_ for s_, tms_ in P["visits"].get(b, {}).items() if s_ in P["sidx"]}
        drones = [dict(ready=-1.0) for _ in range(k)]
        for t in trips:
            idx = np.array([P["sidx"][s] for s, _ in t["stops"]])
            tms = np.array([tm for _, tm in t["stops"]])
            boxes = spare
            for pos, (si, tau) in enumerate(zip(idx, tms)):
                later, tl = idx[pos + 1:], tms[pos + 1:]
                for dr in drones:
                    if dr["ready"] > tau or boxes <= 0:
                        continue
                    cand = np.flatnonzero(reach[si] & ~served)
                    if not len(cand):
                        break
                    plan = None
                    if len(later):
                        # single drop h then rejoin at later stop j: L = d(si,h) + d(h,j)
                        L = dist[si, cand][:, None] + dist[later][:, cand].T                 # cand x later
                        okj = (L <= Rs) & (tau + L / v * 60 + td <= tl[None, :])
                        feas = okj.any(axis=1)
                        if feas.any():
                            own = feas & (near[cand] == si)
                            Lmin = np.where(okj, L, np.inf).min(axis=1)
                            pool_ = own if own.any() else feas
                            pick = np.flatnonzero(pool_)[np.argmin(Lmin[pool_])]          # shortest flight first
                            j = int(np.argmax(okj[pick]))                                  # earliest rejoin stop
                            plan = dict(hs=[cand[pick]], out=float(dist[si, cand[pick]]), kind="rejoin",
                                        L=float(L[pick, j]), j=j)
                    if plan is None:                               # wait rule: back to this stop, next pass of bus
                        own = cand[near[cand] == si]
                        if len(own):
                            hsel = own[np.argmin(dist[si, own])]
                            back = tau + 2 * float(dist[si, hsel]) / v * 60 + td
                            nxt = [x for x in passes.get(si, []) if back <= x <= back + MAX_WAIT]
                            if nxt:
                                plan = dict(hs=[hsel], out=float(dist[si, hsel]), kind="wait",
                                            L=2 * float(dist[si, hsel]), board=min(nxt))
                    if plan is None:
                        continue
                    # extra drops (MID): nearest unserved household in reach that still fits
                    while len(plan["hs"]) < min(nb, boxes):
                        last = plan["hs"][-1]
                        c2 = np.flatnonzero(reach[si] & ~served)
                        c2 = c2[~np.isin(c2, plan["hs"])]
                        if not len(c2):
                            break
                        leg = np.hypot(*(hxy[c2] - hxy[last]).T) / MI
                        base = plan["out"] + leg
                        n = len(plan["hs"]) + 1
                        if plan["kind"] == "rejoin":
                            L2 = base[:, None] + dist[later][:, c2].T
                            ok2 = (L2 <= Rs) & (tau + L2 / v * 60 + n * td <= tl[None, :])
                            f2 = ok2.any(axis=1)
                            if not f2.any():
                                break
                            p2 = np.flatnonzero(f2)[np.argmin(leg[f2])]
                            j2 = int(np.argmax(ok2[p2]))
                            plan.update(hs=plan["hs"] + [c2[p2]], out=float(base[p2]), L=float(L2[p2, j2]), j=j2)
                        else:
                            L2 = base + dist[si, c2]
                            f2 = (L2 <= Rs) & (tau + L2 / v * 60 + n * td <= plan["board"])    # back before the bus
                            if not f2.any():
                                break
                            p2 = np.flatnonzero(f2)[np.argmin(leg[f2])]
                            plan.update(hs=plan["hs"] + [c2[p2]], out=float(base[p2]), L=float(L2[p2]))
                    n = len(plan["hs"])
                    tf = plan["L"] / v * 60 + n * td
                    served[plan["hs"]] = True
                    boxes -= n
                    used_blocks.add(b)
                    fl.append((tf, plan["L"], n, plan["kind"], b))
                    # back in its dock when the bus picks it up; battery swap before the next launch
                    dr["ready"] = (tl[plan["j"]] if plan["kind"] == "rejoin" else plan["board"]) + tt
            boxes_on_trip.append(spare - boxes)
    F = pd.DataFrame(fl, columns=["t_min", "L_mi", "n", "kind", "block"])
    return dict(served=served, reachable=reachable, near=near, flights=F, used_blocks=used_blocks,
                boxes_on_trip=np.array(boxes_on_trip), waits_lost=0)


def evaluate(P, cls, k=None, spare=None, fee=None):
    k = k or BUS_DRONE["docks_per_bus"][cls]
    spare = spare or BUS["spare_boxes_per_trip"]
    fee = BUS["fee"] if fee is None else fee
    d = DRONES[cls]
    S = simulate(P, cls, k, spare)
    F, pool = S["flights"], len(P["h"])
    N = int(S["served"].sum())
    buses = len(S["used_blocks"])
    drones = buses * k
    ops = math.ceil(drones / REMOTE["veh_per_remote"]) if drones else 0
    E = (d["B_kwh"] * F.L_mi / d["R_spec"]).sum()
    cost = dict(fee=fee * N, drone=F.t_min.sum() / 60 * d["price"] / DRONE["H_life"] + E * COMMON["elec_usd_kwh"],
                dock=drones * BUS_DRONE["dock_price"] * T_H / BUS_DRONE["dock_life_h"],
                labor=ops * REMOTE["wage"] * T_H)
    tot = sum(cost.values())
    trips_used = int((S["boxes_on_trip"] > 0).sum())
    row = dict(county=P["county"], mode="Bus + drones", variant=cls, staffing=f"1 op : {REMOTE['veh_per_remote']:g} drones", docks_per_bus=k,
               spare_boxes_per_trip=spare, fee=fee, pool=pool,
               reachable=int(S["reachable"].sum()), reachable_pct=round(100 * S["reachable"].sum() / pool, 1),
               covered=N, coverage_pct=round(100 * N / pool, 1), trips_in_window=len(P["trips"]),
               trips_used=trips_used, stops_reached=len(P["sids"]), buses=buses, vehicles=drones, operators=ops,
               flights=len(F), rejoin_flights=int((F.kind == "rejoin").sum()) if len(F) else 0,
               wait_flights=int((F.kind == "wait").sum()) if len(F) else 0, drones_stranded=S["waits_lost"],
               boxes_per_used_trip=round(S["boxes_on_trip"][S["boxes_on_trip"] > 0].mean(), 1) if trips_used else 0,
               served_per_vehicle_day=round(N / drones, 1) if drones else 0,
               drone_mi_per_delivery=round(F.L_mi.sum() / N, 2) if N else np.nan,
               cost_per_delivery=round(tot / N, 2) if N else np.nan,
               cost_fee=round(cost["fee"] / N, 2) if N else np.nan,
               cost_drone=round((cost["drone"] + cost["dock"]) / N, 2) if N else np.nan,
               cost_labor=round(cost["labor"] / N, 2) if N else np.nan,
               total_cost_day=round(tot, 0), co2_kg_day=round(E * COMMON["g_grid"] / 1000, 1),
               g_co2_per_delivery=round(E * COMMON["g_grid"] / N, 0) if N else np.nan,
               fee_revenue_day=round(fee * N, 0),
               veh_mi_per_delivery=round(F.L_mi.sum() / N, 3) if N else np.nan,
               veh_min_per_delivery=round(F.t_min.sum() / N, 2) if N else np.nan)
    a = np.full(len(P["h"]), -1)
    a[P["ok_idx"]] = np.where(S["served"], 1, np.where(S["reachable"], 0, -1))
    ph = pd.DataFrame({"house_id": P["h"].house_id, "county": P["county"], "variant": cls,
                       "status": pd.Series(a).map({1: "served", 0: "reachable, not served", -1: "not reachable"})})
    # capacity matching per stop: bus passes in the window vs households whose nearest stop it is
    passes = pd.Series([s for t in P["trips"] for s, _ in t["stops"]]).value_counts()
    nr = S["near"]
    per_stop = pd.DataFrame({"stop_id": P["sids"],
                             "bus_passes": [int(passes.get(s, 0)) for s in P["sids"]],
                             "households_nearest": [int((nr == i).sum()) for i in range(len(P["sids"]))],
                             "served": [int(((nr == i) & S["served"]).sum()) for i in range(len(P["sids"]))]})
    per_stop = per_stop.assign(county=P["county"], variant=cls, docks_per_bus=k)
    return row, ph, per_stop


if __name__ == "__main__":
    rows, per_house, stops_tab, sens = [], [], [], []
    for county in COUNTIES:
        t0 = time.time()
        P = prepare(county)
        for cls in CLASSES:
            r, ph, ps = evaluate(P, cls)
            rows.append(r)
            per_house.append(ph)
            stops_tab.append(ps)
            for k in (1, 2, 4):
                for spare in (10, 20, 40):
                    sens.append(evaluate(P, cls, k, spare)[0])
        print(f"{county}: {time.time() - t0:.0f} s")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "bus_drones.csv", index=False)
    pd.concat(per_house).to_csv(OUT / "bus_drones_houses.csv", index=False)
    pd.concat(stops_tab).to_csv(OUT / "bus_drones_stops.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "bus_drones_sensitivity.csv", index=False)
    pd.set_option("display.width", 260)
    print(res.drop(columns=["mode", "staffing", "pool", "fee"]).to_string(index=False))
    sv = pd.DataFrame(sens)
    print(sv.pivot_table(index=["county", "variant", "docks_per_bus"], columns="spare_boxes_per_trip",
                         values=["coverage_pct", "cost_per_delivery"]).round(2).to_string())
