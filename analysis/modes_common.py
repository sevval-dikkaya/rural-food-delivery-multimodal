"""Shared inputs for the multimodal comparison (steps 12+).

Parameters: the group's cost Excel (data/raw/params/Modal_Cost_Parameters_PA_2026.xlsx, 'Base' column) for the
ground modes, and the Representative Drone Models (results/representative/) for the drones.
Road network: TIGER 2024 roads inside each county (same network as step 9), with a travel speed per road class.

Source tags: [X] group cost Excel (Base column), [S] manufacturer spec, [P] government / peer-reviewed,
[A] assumption, [D] team decision.
"""
import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GIS_RAW = ROOT / "data" / "raw" / "gis"
GIS = ROOT / "data" / "processed" / "gis"
# Scenario: 'base' (default) or another named set of settings, chosen with the environment variable
# MODES_SCENARIO (e.g. MODES_SCENARIO=base2 python 17_mode_bus_drones.py). Each scenario writes to its own folders.
SCENARIO = os.environ.get("MODES_SCENARIO", "base")
OUT = ROOT / "results" / ("modes" if SCENARIO == "base" else f"modes_{SCENARIO}")
FIG_DIR = ROOT / "figures" if SCENARIO == "base" else ROOT / "figures" / SCENARIO
OUT.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
CRS_M = "EPSG:26917"
MI = 1609.344
FIPS = {"Crawford": "42039", "Fayette": "42051", "Cameron": "42023"}
COUNTIES = ["Crawford", "Fayette", "Cameron"]

# ------------------------------------------------------------------ group cost Excel
from params_excel import BENEFITS, REMOTE, X  # noqa: E402

COMMON = dict(
    T_h=16.0,                    # [D] length of the delivery day: 16 h, decided by the group (29 Nov 2026)
                                 # [A] costing rule: vehicles run two 8-hour shifts; staff are paid for all T_h hours
    W_lb=5.0,                    # [D] one 5 lb box per household (Excel 'Box weight' Base is 7.5; group decided 5)
    elec_usd_kwh=X[("Energy", "Electricity for charging")],          # [X]
    g_grid=293.0,                # [P] g CO2/kWh, eGRID2023 PA
    g_gasoline=8887.0,           # [P] g CO2 per gallon of gasoline (EPA)
)

VAN = dict(                      # gas Ford Transit-250 cargo, Base column [X]
    label="Van, gas (Ford Transit-250)",
    price=X[("Van – gasoline (Ford Transit cargo)", "Purchase price")],
    mpg=X[("Van – gasoline (Ford Transit cargo)", "Fuel economy")],
    maint_usd_mi=X[("Van – gasoline (Ford Transit cargo)", "Maintenance")],
    payload_lb=X[("Van, gas (Transit-250)", "Payload")],
    engine_h=X[("Vans – all", "Expected engine hours (lifetime)")],
    wage_driver=X[("Vans – all", "Driver wage (PA light-truck drivers)")] * BENEFITS,
    fuel_usd_gal=X[("Energy", "Gasoline, PA regular")],
    autonomy_kit=X[("Vans – autonomous", "Autonomy kit (added to van price)")],
    wage_remote=X[("Remote supervision", "Remote supervisor wage")] * BENEFITS,
    veh_per_remote=X[("Remote supervision", "Vehicles per remote supervisor")],
    load_s_per_box=X[("Handoff (any manual)", "Handling time per delivery")],   # loading at the hub
    stop_min=1.0,                # [A] minutes per household stop (driveway drop)
)

# drones: representative classes + methodology parameters
_cls = pd.read_csv(ROOT / "results" / "representative" / "drone_classes.csv").set_index("drone_class")
_meta = json.load(open(ROOT / "results" / "representative" / "model_meta.json"))["params"]
DRONES = {k: dict(label=_cls.loc[k, "label"], w_max=float(_cls.loc[k, "w_max_lb"]), R_spec=float(_cls.loc[k, "R_spec_mi"]),
                  radius=float(_cls.loc[k, "radius_mi"]), v=float(_cls.loc[k, "v_mph"]), B_kwh=_cls.loc[k, "B_wh"] / 1000,
                  price=float(_cls.loc[k, "P_drone"])) for k in _cls.index}
DRONE = dict(t_d_min=_meta["t_d"], t_turn_min=_meta["t_turn"], wage_op=_meta["c_op"], H_life=_meta["H_life"])
assert abs(DRONE["wage_op"] - REMOTE["wage"]) < 0.01, "rerun step 07 (operator wage)"
# drones are always remotely operated at the Excel remote wage: 1 op : 5 is the Excel supervision ratio (same rule as
# the autonomous van); 1 op : 20 is the higher-automation case; 'autonomous' (no operator) is a cost floor only
STAFFING_DRONE = {"1 op : 1 drone": 1, "1 op : 5 drones": 5, "1 op : 20 drones": 20, "autonomous": np.inf}

# R_spec, radius and v in drone_classes.csv are rounded; recompute from the methodology's exact values
_exact = {"LOW": (12.0, 59.0), "MID": (32 / 1.609344, 72 / 1.609344), "HIGH": (16 / 1.609344, 15 * 3.6 / 1.609344)}
for k, (r, v) in _exact.items():
    DRONES[k]["R_spec"], DRONES[k]["radius"], DRONES[k]["v"] = r, r / 2, v

# ------------------------------------------------------------------ road speeds [A]
# TIGER MTFCC classes: S1100 primary (limited access), S1200 secondary (US/state routes), S1400 local,
# S1500 vehicular trail, S1630 ramp, S1640 service drive, S1730 alley, S1740 private road, S1780 parking lot.
SPEED_MPH = {"S1100": 55, "S1200": 45, "S1400": 30, "S1500": 10, "S1630": 30, "S1640": 15,
             "S1730": 10, "S1740": 15, "S1780": 5}
ROAD_SKIP = {"S1710", "S1720", "S1750", "S1820", "S1830"}   # same exclusions as step 9 (not drivable)
OFFROAD_MPH = 5.0                                            # [A] point-to-road walk-in / driveway


def houses(county):
    h = pd.read_csv(GIS / "houses.csv")
    return h[h.county == county].reset_index(drop=True)


def hub(county):
    hb = pd.read_csv(GIS / "hubs.csv")
    return hb[(hb.county == county) & hb.kind.str.startswith("hub")].iloc[0]


class RoadNet:
    """Undirected county road graph (TIGER lines noded at crossings), edge weights = length and travel time.
    Points are snapped to the nearer end of their nearest segment of the hub-connected network; the snap adds
    the straight offset plus the distance along the segment (at the segment speed, offset at OFFROAD_MPH)."""

    def __init__(self, county):
        import shapely
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from shapely.ops import unary_union
        roads = gpd.read_file(f"zip://{GIS_RAW / 'census' / f'tl_2024_{FIPS[county]}_roads.zip'}").to_crs(CRS_M)
        roads = roads[~roads.MTFCC.isin(ROAD_SKIP)].reset_index(drop=True)
        merged = unary_union(list(roads.geometry))
        segs = np.array([g for g in merged.geoms if g.length > 0])
        # road class of each noded segment = class of the original road under its midpoint
        mid = shapely.line_interpolate_point(segs, 0.5, normalized=True)
        src = shapely.STRtree(roads.geometry.values).nearest(mid)
        mph = roads.MTFCC.iloc[src].map(SPEED_MPH).fillna(20).to_numpy()
        ends = np.array([(*g.coords[0][:2], *g.coords[-1][:2]) for g in segs]).reshape(-1, 2)
        uniq, inv = np.unique(np.round(ends, 2), axis=0, return_inverse=True)
        inv = inv.ravel()
        u, v, n = inv[0::2], inv[1::2], int(inv.max()) + 1
        length = shapely.length(segs)
        minutes = length / MI / mph * 60

        def graph(w):
            e = pd.DataFrame({"a": np.minimum(u, v), "b": np.maximum(u, v), "w": w})
            e = e[e.a != e.b].groupby(["a", "b"], as_index=False).w.min()
            return coo_matrix((e.w, (e.a, e.b)), shape=(n, n)).tocsr()

        self.g_len, self.g_min = graph(length), graph(minutes)
        hb = hub(county)
        hxy = gpd.GeoSeries(gpd.points_from_xy([hb.lon], [hb.lat]), crs=4326).to_crs(CRS_M).iloc[0]
        comp = connected_components(self.g_len, directed=False)[1]
        e0 = int(shapely.STRtree(segs).nearest(hxy))
        self.keep = np.flatnonzero(comp[u] == comp[u[e0]])
        self.node_xy = uniq                                  # metres, one row per graph node
        self.node_ok = comp == comp[u[e0]]                   # node is on the hub-connected network
        self.segs, self.u, self.v, self.length, self.mph = segs, u, v, length, mph
        self.n_nodes = n
        self.hub_xy = hxy

    def snap(self, xy):
        """xy: N x 2 metres -> (node, extra_mi, extra_min) for each point."""
        import shapely
        P = shapely.points(xy)
        i = self.keep[shapely.STRtree(self.segs[self.keep]).nearest(P)]
        t = shapely.line_locate_point(self.segs[i], P)
        off = shapely.distance(self.segs[i], P)
        to_u = t <= self.length[i] - t
        node = np.where(to_u, self.u[i], self.v[i])
        along = np.where(to_u, t, self.length[i] - t)
        extra_mi = (off + along) / MI
        extra_min = off / MI / OFFROAD_MPH * 60 + along / MI / self.mph[i] * 60
        return node, extra_mi, extra_min

    def snap_ends(self, xy):
        """xy: N x 2 metres -> (segment, u node, v node, miles to u, miles to v, offset mi, position along mi)."""
        import shapely
        P = shapely.points(xy)
        i = self.keep[shapely.STRtree(self.segs[self.keep]).nearest(P)]
        t = shapely.line_locate_point(self.segs[i], P)
        off = shapely.distance(self.segs[i], P)
        return i, self.u[i], self.v[i], (off + t) / MI, (off + self.length[i] - t) / MI, off / MI, t / MI

    def matrices(self, nodes):
        """All-pairs shortest (miles, minutes) between the given graph nodes (unique), float32."""
        from scipy.sparse.csgraph import dijkstra
        nodes = np.asarray(nodes)
        D = np.empty((len(nodes), len(nodes)), np.float32)
        Tm = np.empty_like(D)
        for s in range(0, len(nodes), 400):
            idx = nodes[s:s + 400]
            D[s:s + 400] = dijkstra(self.g_len, directed=False, indices=idx)[:, nodes] / MI
            Tm[s:s + 400] = dijkstra(self.g_min, directed=False, indices=idx)[:, nodes]
        return D, Tm


def pack(minutes, cap):
    """First-fit decreasing: number of bins of size cap needed for the items (minutes)."""
    bins = []
    for x in sorted(minutes, reverse=True):
        for i, b in enumerate(bins):
            if b + x <= cap:
                bins[i] += x
                break
        else:
            bins.append(x)
    return len(bins)


def flights(xy, d_out, boxes, R_spec):
    """Greedy multi-drop drone flights from one launch point (steps 12 and 15).
    xy: household coordinates (m); d_out: flight distance launch point -> household (mi).
    Seed each flight with the farthest unserved household, then add the nearest unserved household whose straight
    leg still lets the drone return within R_spec; stop when the boxes run out or nothing fits.
    Returns a list of (index list, flight length in miles)."""
    left = np.ones(len(d_out), bool)
    out = []
    while left.any():
        cand = np.flatnonzero(left)
        cur = cand[np.argmax(d_out[cand])]
        seq, L = [cur], d_out[cur]
        left[cur] = False
        while len(seq) < boxes:
            cand = np.flatnonzero(left)
            if not len(cand):
                break
            leg = np.hypot(*(xy[cand] - xy[cur]).T) / MI
            ok = L + leg + d_out[cand] <= R_spec + 1e-9
            if not ok.any():
                break
            k = np.flatnonzero(ok)[np.argmin(leg[ok])]
            cur = cand[k]
            L += leg[k]
            seq.append(cur)
            left[cur] = False
        out.append((seq, L + d_out[cur]))
    return out


def restricted_land(county):
    """Union of restricted land (State Game Lands, State Parks, Wild/Natural Areas) in the county, metres, prepared."""
    import shapely
    g = gpd.read_file(GIS / "three_counties.gpkg", layer="lands")
    u = shapely.unary_union(g[(g.county == county) & (g.status == "restricted")].to_crs(CRS_M).geometry.values)
    shapely.prepare(u)
    return u


def clear_pairs(src_xy, hxy, rho_mi, restricted):
    """(source, household, miles) for every pair within rho_mi whose straight leg avoids restricted land."""
    import shapely
    from scipy.spatial import cKDTree
    lists = cKDTree(hxy).query_ball_point(src_xy, r=rho_mi * MI)
    ci = np.repeat(np.arange(len(src_xy)), [len(x) for x in lists])
    hi = np.concatenate([np.asarray(x, int) for x in lists]) if len(lists) else np.zeros(0, int)
    ok = np.ones(len(ci), bool)
    for s0 in range(0, len(ci), 500_000):
        sl = slice(s0, s0 + 500_000)
        legs = shapely.linestrings(np.stack([src_xy[ci[sl]], hxy[hi[sl]]], axis=1))
        ok[sl] = ~shapely.intersects(legs, restricted)
    ci, hi = ci[ok], hi[ok]
    return ci, hi, np.hypot(*(src_xy[ci] - hxy[hi]).T) / MI


def county_polygon(county):
    g = gpd.read_file(GIS / "three_counties.gpkg", layer="counties").to_crs(CRS_M)
    return g[g.NAME.str.startswith(county)].geometry.iloc[0]


# Bus + drones (step 17) [A]: docks on each bus roof (LOW and MID only), dock price and life
BUS_DRONE = dict(
    docks_per_bus={"LOW": 2, "MID": 2},     # [A] roof docks per bus; HIGH (2.8 x 3.1 m) does not fit a bus roof
    dock_price=17500.0,                       # [S] DJI Dock 3 class, vehicle-mountable (results/representative/prices.json)
    dock_life_h=10000.0,                      # [A] dock life: 5 years x 2,000 operating hours
)

# Van + drones (step 15) [A]: drones carried per van and the stop overhead at each launch point
VAN_DRONE = dict(
    drones_per_van={"LOW": 4, "MID": 4, "HIGH": 2},   # [A] HIGH is 2.8 x 3.1 m unfolded; two folded units per van
    setup_min=2.0,                                     # [A] park, open the van, set up the drones at each stop
    grid_mi=1.0,                                       # candidate launch points: 1-mi grid snapped to the road network
)


# ------------------------------------------------------------------ delivery robots (pods), Excel Base [X]
_POD = "Pod (Clevon 1 / Nuro R3 class)"
ROBOT = dict(
    price=X[(_POD, "Purchase price")], kwh_mi=X[(_POD, "Energy use")], maint_usd_mi=X[(_POD, "Maintenance")],
    life_h=X[(_POD, "Lifetime hours")], boxes=int(X[(_POD, "Deliveries per trip (n_assistances)")]),
    range_mi=X[(_POD, "Range per charge")], mph=X[(_POD, "Top speed")],
    stop_min=2.0,            # [A] at each household: customer opens the compartment
    charge_min_per_mi=1.0,   # [A] ~1 h to recharge 60 mi of range (TxDOT Arlington pilot: about 1 h to charge)
    handoff_s=X[("Handoff (any manual)", "Handling time per delivery")],     # loading a box into the robot
    wage_handoff=X[("Parcel hub (staffed)", "Operator wage")] * BENEFITS,  # who loads the robot at the stop
)

# ------------------------------------------------------------------ self-pickup (parcel hub pairs) [A]
PICKUP = dict(
    walk_mi=1.0,        # [A] households without a vehicle walk at most 1 mi (road distance) to a pickup point
    drive_mi=10.0,      # [A] households with a vehicle drive at most 10 mi
    min_gain=10.0,      # [A] a pickup point opens only if it adds >= 10 expected households (sample)
    site_setup_min=5.0,  # [A] van stop at a pickup point: park and hand over, plus the Excel handling time per box
    categories=("place_of_worship", "fire_station", "post_office", "library", "community_centre", "townhall",
                "social_facility"),   # volunteer-run community sites from OpenStreetMap (schools left out)
)


def pickup_sites(county):
    """Candidate volunteer pickup points: OSM community sites in the county plus the known food pantries."""
    g = gpd.read_file(GIS_RAW / "osm" / "extract" / f"{county.lower()}_hub_candidates.gpkg").to_crs(4326)
    g = g[g.amenity.isin(PICKUP["categories"])]
    pts = g.geometry.representative_point()
    a = pd.DataFrame({"name": g.name.fillna(g.amenity).values, "kind": g.amenity.values,
                      "lon": pts.x.values, "lat": pts.y.values})
    pan = pd.read_csv(GIS / "pantries.csv")
    pan = pan[pan.county == county]
    b = pd.DataFrame({"name": pan.name, "kind": "food_pantry", "lon": pan.lon, "lat": pan.lat})
    out = pd.concat([a, b], ignore_index=True)
    poly = county_polygon(county)
    xy = to_xy(out.lon, out.lat)
    import shapely
    return out[shapely.contains_xy(poly, xy[:, 0], xy[:, 1])].reset_index(drop=True)


def road_miles(net, src_xy, dst_xy):
    """Road miles from each source point to each destination point (len(src) x len(dst)). Each point is attached
    to its nearest road segment; both ends of the segment are tried (and the direct path along a shared segment)."""
    from scipy.sparse.csgraph import dijkstra
    si, su, sv, sdu, sdv, soff, st_ = net.snap_ends(src_xy)
    di, du, dv, ddu, ddv, doff, dt_ = net.snap_ends(dst_xy)
    us = np.unique(np.r_[su, sv])
    pos = {n: k for k, n in enumerate(us)}
    M = np.empty((len(us), 2, len(du)), np.float32)
    for s0 in range(0, len(us), 300):
        dj = dijkstra(net.g_len, directed=False, indices=us[s0:s0 + 300]) / MI
        M[s0:s0 + 300, 0] = dj[:, du]
        M[s0:s0 + 300, 1] = dj[:, dv]
    iu = np.array([pos[n] for n in su])
    iv = np.array([pos[n] for n in sv])
    D = np.minimum.reduce([sdu[:, None] + M[iu, 0] + ddu[None, :], sdu[:, None] + M[iu, 1] + ddv[None, :],
                           sdv[:, None] + M[iv, 0] + ddu[None, :], sdv[:, None] + M[iv, 1] + ddv[None, :]])
    same = si[:, None] == di[None, :]
    if same.any():
        direct = soff[:, None] + doff[None, :] + np.abs(st_[:, None] - dt_[None, :])
        D = np.where(same, np.minimum(D, direct), D)
    return D.astype(np.float32)


def self_pickup(D, p_noveh):
    """Expected coverage of each household (0..1) given road miles D (sites x households) to the open sites."""
    if not len(D):
        return np.zeros(D.shape[1])
    m = D.min(axis=0)
    return p_noveh * (m <= PICKUP["walk_mi"]) + (1 - p_noveh) * (m <= PICKUP["drive_mi"])


def greedy_sites(D, p_noveh):
    """Open pickup sites one by one by expected coverage added, while a site adds >= min_gain households."""
    chosen, cur = [], np.zeros(D.shape[1])
    walk, drive = D <= PICKUP["walk_mi"], D <= PICKUP["drive_mi"]
    cov_w, cov_d = np.zeros(D.shape[1], bool), np.zeros(D.shape[1], bool)
    while True:
        gain = (p_noveh * (walk & ~cov_w)).sum(axis=1) + ((1 - p_noveh) * (drive & ~cov_d)).sum(axis=1)
        if len(chosen):
            gain[chosen] = -1
        j = int(np.argmax(gain))
        if gain[j] < PICKUP["min_gain"]:
            break
        chosen.append(j)
        cov_w |= walk[j]
        cov_d |= drive[j]
    return np.array(chosen, int)


# ------------------------------------------------------------------ bus timetables (GTFS)
GTFS_DIR = {"Crawford": "gtfs_catabus", "Fayette": "gtfs_fact", "Cameron": "gtfs_rideata"}
BUS = dict(
    day="20261209",              # reference weekday (Wednesday of the step-9 reference week)
    window=(6 * 60, 22 * 60),    # [A] the 16-hour delivery day, 06:00-22:00: all Crawford hub trips; one early trip
                                 #     in Fayette (05:40) and one in Cameron (05:24) fall outside it
    spare_boxes_per_trip=20,     # [A] boxes a bus can take on one trip in its spare space
    fee=X[("Bus", "p_assistance (fee per delivery for spare bus space)")],          # [X] $ per box
    hub_radius_m=150.0,          # stops within this distance of the hub point count as the hub
)


def bus_allocate(trips, demand, spare=None):
    """Load boxes on bus trips (time order) for the stops each trip reaches, up to `spare` boxes per trip.
    demand: {stop_id: boxes}. Returns (delivered {stop_id: boxes}, first arrival minute {stop_id: t}, boxes per trip,
    arrival batches {stop_id: [(minute, boxes), ...]})."""
    spare = spare or BUS["spare_boxes_per_trip"]
    rem = {s: int(b) for s, b in demand.items() if b > 0}
    got, first, per_trip, batches = {}, {}, [], {}
    for t in trips:
        room = spare
        for s, tm in t["stops"]:
            if room <= 0:
                break
            n = min(rem.get(s, 0), room)
            if n:
                rem[s] -= n
                room -= n
                got[s] = got.get(s, 0) + n
                first.setdefault(s, tm)
                batches.setdefault(s, []).append((tm, n))
        per_trip.append(spare - room)
    return got, first, np.array(per_trip), batches


def _minutes(hms):
    h, m, s_ = hms.str.strip().str.split(":", expand=True).astype(int).T.values
    return h * 60 + m + s_ / 60


def bus_trips(county):
    """Bus trips that leave the county hub inside the delivery window, with the county stops they reach afterwards.
    Returns (trips, stops): trips = list of dict(trip_id, route, block, t_hub, stops=[(stop_id, minute), ...]) in
    order of hub departure; stops = county stops (stops.csv rows) indexed by stop_id (str)."""
    d = GIS_RAW / "transit" / GTFS_DIR[county]
    rd = lambda f: pd.read_csv(d / f, dtype=str) if (d / f).exists() else None
    trips, st, routes = rd("trips.txt"), rd("stop_times.txt"), rd("routes.txt")
    day, active = BUS["day"], set()
    cal, cd = rd("calendar.txt"), rd("calendar_dates.txt")
    if cal is not None:
        dow = pd.Timestamp(day).day_name().lower()
        active |= set(cal[(cal[dow] == "1") & (cal.start_date <= day) & (cal.end_date >= day)].service_id)
    if cd is not None:
        cd = cd[cd.date == day]
        active |= set(cd[cd.exception_type == "1"].service_id)
        active -= set(cd[cd.exception_type == "2"].service_id)
    trips = trips[trips.service_id.isin(active)]
    rname = routes.set_index("route_id")
    rname = rname.route_short_name.fillna(rname.route_long_name)
    stops = pd.read_csv(GIS / "stops.csv", dtype={"stop_id": str})
    stops = stops[stops.county == county].set_index("stop_id")
    hb = hub(county)
    sxy = to_xy(stops.lon, stops.lat)
    hxy = to_xy([hb.lon], [hb.lat])[0]
    hub_ids = set(stops.index[np.hypot(*(sxy - hxy).T) <= BUS["hub_radius_m"]])
    st = st[st.trip_id.isin(trips.trip_id)].copy()
    st = st[st.departure_time.notna() & (st.departure_time.str.strip() != "")]
    st["t"] = _minutes(st.departure_time)
    st["seq"] = st.stop_sequence.astype(int)
    st = st.sort_values(["trip_id", "seq"])
    info = trips.set_index("trip_id")
    w0, w1 = BUS["window"]
    out = []
    for tid, g in st.groupby("trip_id", sort=False):
        at_hub = g[g.stop_id.isin(hub_ids) & (g.t >= w0) & (g.t < w1)]
        if not len(at_hub):
            continue
        h0 = at_hub.iloc[0]
        after = g[(g.seq > h0.seq) & g.stop_id.isin(stops.index) & ~g.stop_id.isin(hub_ids) & (g.t <= w1)]
        after = after.drop_duplicates("stop_id")
        if not len(after):
            continue
        out.append(dict(trip_id=tid, route=rname.get(info.route_id[tid], info.route_id[tid]),
                        block=info.block_id[tid] if isinstance(info.block_id[tid], str) else tid,
                        t_hub=float(h0.t), stops=list(zip(after.stop_id, after.t.astype(float)))))
    out.sort(key=lambda x: x["t_hub"])
    return out, stops


def bus_visits(county):
    """{block: {stop_id: [departure minute, ...]}}: every visit inside the delivery window that the buses of the
    hub-passing blocks make to county stops other than the hub (all their trips, before or after the hub, layovers
    included; departure time = when the bus leaves the stop)."""
    trips_hub, stops = bus_trips(county)
    blocks = {t["block"] for t in trips_hub}
    d = GIS_RAW / "transit" / GTFS_DIR[county]
    rd = lambda f: pd.read_csv(d / f, dtype=str) if (d / f).exists() else None
    trips, st = rd("trips.txt"), rd("stop_times.txt")
    ids = {t["trip_id"] for t in trips_hub}
    # same service day as bus_trips: keep trips of the hub-passing blocks that run on that day
    svc = set(trips[trips.trip_id.isin(ids)].service_id)
    trips = trips[trips.service_id.isin(svc)].copy()
    trips["blk"] = trips.block_id.where(trips.block_id.notna(), trips.trip_id)
    trips = trips[trips.blk.isin(blocks) | trips.trip_id.isin(ids)]
    hb = hub(county)
    sxy = to_xy(stops.lon, stops.lat)
    hxy = to_xy([hb.lon], [hb.lat])[0]
    hub_ids = set(stops.index[np.hypot(*(sxy - hxy).T) <= BUS["hub_radius_m"]])
    st = st[st.trip_id.isin(trips.trip_id) & st.stop_id.isin(stops.index) & ~st.stop_id.isin(hub_ids)].copy()
    st = st[st.departure_time.notna() & (st.departure_time.str.strip() != "")]
    st["t"] = _minutes(st.departure_time)
    w0, w1 = BUS["window"]
    st = st[(st.t >= w0) & (st.t <= w1)]
    blk = trips.set_index("trip_id").blk
    tid2block = {t["trip_id"]: t["block"] for t in trips_hub}
    out = {}
    for r in st.itertuples():
        b = tid2block.get(r.trip_id, blk[r.trip_id])
        out.setdefault(b, {}).setdefault(r.stop_id, []).append(float(r.t))
    for b in out:
        for s_ in out[b]:
            out[b][s_].sort()
    return out


def to_xy(lon, lat):
    g = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(CRS_M)
    return np.c_[g.x, g.y]


# ------------------------------------------------------------------ named scenarios (overrides of the base settings)
# base2 [D 2 Dec 2026, Sevval]: transit fee $0.50 per box (both bus chains), 30 s per drone drop, 5 roof docks per bus;
# everything else as in base. The mix step also tries bus + drones / bus + robots with vans for the rest.
SCENARIOS = {
    "base2": dict(fee=0.50, t_d_min=0.5, docks_per_bus=5, bus_mixes=True),
    # base2_s20 [D 2 Dec 2026, Sevval]: base2 with 1 remote supervisor per 20 drones, pods and autonomous vans
    "base2_s20": dict(fee=0.50, t_d_min=0.5, docks_per_bus=5, bus_mixes=True, supervision=20),
}
BUS_MIXES = False
if SCENARIO != "base":
    _s = SCENARIOS[SCENARIO]
    BUS["fee"] = _s["fee"]
    DRONE["t_d_min"] = _s["t_d_min"]
    BUS_DRONE["docks_per_bus"] = {k: _s["docks_per_bus"] for k in BUS_DRONE["docks_per_bus"]}
    BUS_MIXES = _s["bus_mixes"]
    if "supervision" in _s:
        REMOTE["veh_per_remote"] = VAN["veh_per_remote"] = _s["supervision"]
# representative staffing labels (follow the supervision ratio of the scenario)
SUP = int(REMOTE["veh_per_remote"])
STAFF_DRONE_REP = f"1 op : {SUP} drones"
STAFF_POD_REP = f"1 remote : {SUP} pods"
assert STAFF_DRONE_REP in STAFFING_DRONE
