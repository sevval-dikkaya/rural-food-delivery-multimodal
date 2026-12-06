"""Step 18 - Rural Bus + Parcel Hub (volunteering + self pick-up at bus stops).

Boxes ride the bus (real weekday timetable, trips leaving the county hub in BUS['window'], 06:00-22:00, at most
BUS['spare_boxes_per_trip'] boxes per trip) to stops where volunteers hand them out. Candidate pickup points are the
stops these trips reach. Self-pickup rule as in step 16 (1 mi walking without a vehicle, 10 mi driving
with one).
Capacity-aware allocation: each trip, in time order, fills its spare boxes at the stops it reaches with the unserved
households most likely to collect there (a household gets a box at the first suitable stop with room). Households no
trip can carry a box for in the day are not served (capacity-limited). Every stop that receives boxes has volunteers.
Coverage = expected collected boxes; cost per delivery = fee x boxes / expected collections. Cost: the transit fee p per box (Excel). The volunteer stops cost
nothing (group framework); the households' own trips are not costed. Annual fee revenue for the transit agency is
reported for 12 monthly delivery days.
"""
import numpy as np
import pandas as pd

from modes_common import BUS, COUNTIES, OUT, PICKUP, RoadNet, bus_trips, houses, road_miles, to_xy

DAYS_PER_YEAR = 12          # [A] one monthly food box per household


def run(county, spare=None, fee=None):
    fee = BUS["fee"] if fee is None else fee
    spare = spare or BUS["spare_boxes_per_trip"]
    h = houses(county)
    pool = len(h)
    p = h.bg_share_no_vehicle.fillna(h.bg_share_no_vehicle.mean()).to_numpy()
    trips, stops = bus_trips(county)
    sids = sorted({s for t in trips for s, _ in t["stops"]})
    base = dict(county=county, mode="Bus + Parcel Hub", variant="Bus", staffing="volunteers", pool=pool, fee=fee,
                spare_boxes_per_trip=spare, trips_in_window=len(trips), stops_reached=len(sids))
    if not sids:
        return dict(base, covered=0, coverage_pct=0.0), None
    net = RoadNet(county)
    D = road_miles(net, to_xy(stops.loc[sids, "lon"], stops.loc[sids, "lat"]), to_xy(h.lon, h.lat))
    Q = p[None, :] * (D <= PICKUP["walk_mi"]) + (1 - p[None, :]) * (D <= PICKUP["drive_mi"])   # stops x households
    sidx = {s: i for i, s in enumerate(sids)}
    # capacity-aware allocation: each trip, in time order, fills its spare boxes at the stops it reaches, for the
    # unserved households most likely to collect there (a box goes to the first stop on the trip that suits them)
    served_q = np.zeros(pool)
    site = np.full(pool, -1)
    per_trip = []
    for t in trips:
        room = spare
        for s, _ in t["stops"]:
            if room <= 0:
                break
            i = sidx[s]
            cand = np.flatnonzero((Q[i] > 0) & (site < 0))
            if not len(cand):
                continue
            take = cand[np.argsort(-Q[i, cand])][:room]
            site[take] = i
            served_q[take] = Q[i, take]
            room -= len(take)
        per_trip.append(spare - room)
    per_trip = np.array(per_trip)
    boxes = int((site >= 0).sum())
    used = np.unique(site[site >= 0])
    N = float(served_q.sum())
    unlimited = Q.max(axis=0)
    m = np.where(site >= 0, D[np.maximum(site, 0), np.arange(pool)], np.nan)
    walk = (site >= 0) & (m <= PICKUP["walk_mi"])
    row = dict(base, sites_open=len(used), boxes=boxes, covered=round(N, 0), coverage_pct=round(100 * N / pool, 3),
               reach_households=int((unlimited > 0).sum()),
               coverage_if_unlimited_pct=round(100 * unlimited.mean(), 3),
               zero_vehicle_reach_pct=round(100 * (p * walk).sum() / p.sum(), 3),   # 3 decimals: reports round it once
               trips_used=int((per_trip > 0).sum()), boxes_per_used_trip=round(per_trip[per_trip > 0].mean(), 1),
               household_mi_to_pickup=round(float(np.nansum(m * served_q) / N), 2) if N else np.nan,
               vehicles=0, operators=0, cost_per_delivery=round(fee * boxes / N, 2) if N else np.nan,
               cost_fee=round(fee * boxes / N, 2) if N else np.nan,
               total_cost_day=round(fee * boxes, 0), co2_kg_day=0.0, g_co2_per_delivery=0.0,
               fee_revenue_day=round(fee * boxes, 0), fee_revenue_year=round(fee * boxes * DAYS_PER_YEAR, 0),
               veh_mi_per_delivery=0.0, veh_min_per_delivery=0.0)
    st = pd.DataFrame({"county": county, "stop_id": [sids[i] for i in used],
                       "stop_name": stops.loc[[sids[i] for i in used], "stop_name"].values,
                       "boxes": [int((site == i).sum()) for i in used]})
    ph = pd.DataFrame({"house_id": h.house_id, "county": county, "pickup_prob": served_q.round(3),
                       "reach_prob": unlimited.round(3),
                       "stop_id": [sids[i] if i >= 0 else "" for i in site]})
    return row, (st, ph)


if __name__ == "__main__":
    rows, st, ph, sens = [], [], [], []
    for county in COUNTIES:
        r, x = run(county)
        rows.append(r)
        if x is not None:
            st.append(x[0])
            ph.append(x[1])
        for spare in (10, 20, 40):
            sens.append(run(county, spare)[0])
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "bus_hub.csv", index=False)
    pd.concat(st).to_csv(OUT / "bus_hub_sites.csv", index=False)
    pd.concat(ph).to_csv(OUT / "bus_hub_houses.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "bus_hub_sensitivity.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.drop(columns=["mode", "staffing", "variant"]).to_string(index=False))
    print(pd.DataFrame(sens)[["county", "spare_boxes_per_trip", "coverage_pct", "coverage_if_unlimited_pct"]])
