"""Step 9 - Household points, bus stops and one launch hub for Crawford, Fayette and Cameron.

Method (see README, "GIS layer"):
  1. Target count  = 10% of occupied households (ACS 2020-24 5-year, table B25002).
  2. Spatial spread = each block group gets its ACS occupied households, split over its 2020
     Census blocks in proportion to estimated occupied units: min(housing units, block
     population / persons per household in the block group). This keeps vacant seasonal
     cabins from attracting households. Integer counts per block come from systematic
     sampling along the GEOID-ordered list (exact county total, geographically balanced).
  3. Locations     = random residential buildings (FEMA USA Structures) inside each block.
     Fallbacks when a block has too few: repeat multi-family buildings, then house-sized
     Microsoft footprints (75-450 m2), then larger Microsoft footprints with repeats
     (apartment blocks FEMA did not class as residential), then a random point beside a
     local road inside the block, then a random point in the block.
  4. Hub           = centre of ALL occupied households (weighted geometric median, so it
     does not depend on the random sample), moved to the busiest bus stop location within
     HUB_RADIUS_MI miles of that centre (stops that run on all five weekdays only).
  5. Road distance = shortest path from the hub to each house over the TIGER 2024 road
     network of the county (see road_distances).
Outputs: data/processed/gis/*.csv, data/processed/gis/three_counties.gpkg,
         results/gis_summary.json, results/gis_validation.csv
"""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
RAW, GIS = ROOT / "data" / "raw", ROOT / "data" / "raw" / "gis"
OUT = ROOT / "data" / "processed" / "gis"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 12645
SHARE = 0.10                      # share of occupied households to place
CRS_M = "EPSG:26917"              # UTM 17N, metres (all three counties)
MI = 1609.344
COUNTIES = {"Crawford": "42039", "Fayette": "42051", "Cameron": "42023"}
GTFS = {"Crawford": "gtfs_catabus", "Fayette": "gtfs_fact", "Cameron": "gtfs_rideata"}
REF_WEEK = ["20261207", "20261208", "20261209", "20261210", "20261211"]
# residential buildings that are not ordinary homes
EXCLUDE_OCC = {"Temporary Lodging", "Nursing Home", "Institutional Dormitory"}
MS_AREA = (75, 450)               # m2, house-sized Microsoft footprints
# Microsoft footprints inside FEMA buildings of these classes are not homes
NON_HOME_CLS = {"Agriculture", "Commercial", "Industrial", "Education", "Assembly", "Utility and Misc"}
HUB_RADIUS_MI = 2.0               # hub: busiest stop location within this distance of the centre of households
# TIGER classes left out of the drivable network: walkway, stairway, census-internal, bike path, bridle path
ROAD_SKIP = {"S1710", "S1720", "S1750", "S1820", "S1830"}
LOCAL_ROADS = {"S1200", "S1400"}  # secondary and local roads

acs = pd.read_csv(GIS / "census" / "acs5_2024_bg_housing_vehicles_3counties.csv", dtype={"geoid": str, "cty": str})
acs = acs[acs.geoid.str.len() == 12].set_index("geoid")
blocks_all = gpd.read_file(f"zip://{RAW / 'tl_2020_42_tabblock20.zip'}",
                           columns=["COUNTYFP20", "GEOID20", "HOUSING20", "POP20", "ALAND20"])
county_poly = gpd.read_file(f"zip://{RAW / 'tl_2020_us_county.zip'}")
county_poly = county_poly[county_poly.STATEFP == "42"].to_crs(CRS_M)


def systematic_counts(expected, rng):
    """Integer counts with E[count] = expected and sum = round(sum(expected))."""
    n = int(round(expected.sum()))
    cum = np.concatenate([[0], np.cumsum(expected * n / expected.sum())])
    picks = rng.uniform(0, 1) + np.arange(n)
    return np.histogram(picks, bins=cum)[0]


def geometric_median(xy, w=None, tol=0.01):
    w = np.ones(len(xy)) if w is None else np.asarray(w, float)
    p = (xy * w[:, None]).sum(axis=0) / w.sum()
    for _ in range(2000):
        d = np.maximum(np.linalg.norm(xy - p, axis=1), 1e-9)
        q = (xy * (w / d)[:, None]).sum(axis=0) / (w / d).sum()
        if np.linalg.norm(q - p) < tol:
            return q
        p = q
    return p


def random_points_on_lines(geom, k, rng):
    return [geom.interpolate(rng.uniform(0, geom.length)) for _ in range(k)]


def random_points_in_poly(poly, k, rng):
    pts, (x0, y0, x1, y1) = [], poly.bounds
    while len(pts) < k:
        p = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
        if poly.contains(p):
            pts.append(p)
    return pts


def road_distances(roads, origin, pts):
    """Shortest road distance (metres) from `origin` to each point in `pts` (N x 2 array).

    The TIGER lines are split at every crossing, which also removes duplicate segments. The
    origin and the points are attached to the nearest road segment of the part of the network
    connected to the origin; the straight walk from point to road is added to the distance.
    One-way streets and grade separations are ignored, and roads outside the county are not used.
    Returns (distance, offset from point to road, info dict).
    """
    import shapely
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    merged = unary_union(list(roads[~roads.MTFCC.isin(ROAD_SKIP)].geometry))
    segs = np.array([g for g in merged.geoms if g.length > 0])
    ends = np.array([(*g.coords[0][:2], *g.coords[-1][:2]) for g in segs]).reshape(-1, 2)
    _, inv = np.unique(np.round(ends, 2), axis=0, return_inverse=True)
    inv = inv.ravel()
    u, v, n = inv[0::2], inv[1::2], int(inv.max()) + 1
    length = shapely.length(segs)

    def graph(uu, vv, ww, size):                        # undirected; keep the shortest of parallel segments
        e = pd.DataFrame({"a": np.minimum(uu, vv), "b": np.maximum(uu, vv), "w": ww})
        e = e[e.a != e.b].groupby(["a", "b"], as_index=False).w.min()
        return coo_matrix((e.w, (e.a, e.b)), shape=(size, size)).tocsr()

    o = Point(origin)
    e0 = int(shapely.STRtree(segs).nearest(o))
    comp = connected_components(graph(u, v, length, n), directed=False)[1]
    keep = np.flatnonzero(comp[u] == comp[u[e0]])        # the network connected to the origin
    t0 = float(segs[e0].project(o))
    g = graph(np.r_[u, n, n], np.r_[v, u[e0], v[e0]], np.r_[length, t0, length[e0] - t0], n + 1)
    dist = dijkstra(g, directed=False, indices=n)
    P = shapely.points(pts)
    i = keep[shapely.STRtree(segs[keep]).nearest(P)]
    t = shapely.line_locate_point(segs[i], P)
    off = shapely.distance(segs[i], P)
    d = np.minimum(dist[u[i]] + t, dist[v[i]] + length[i] - t)
    d = np.where(i == e0, np.minimum(d, np.abs(t - t0)), d)   # on the origin's own segment
    d = d + off + float(segs[e0].distance(o))
    assert np.isfinite(d).all()
    return d, off, {"road_network_miles": round(float(length.sum() / MI), 1),
                    "share_of_network_connected_to_hub": round(float(length[keep].sum() / length.sum()), 4)}


def weekday_trips(feed_dir):
    """Average weekday trips per stop in the reference week (distinct trips serving the stop)."""
    rd = lambda f: pd.read_csv(feed_dir / f, dtype=str)
    trips, st = rd("trips.txt"), rd("stop_times.txt")
    per_day, week_trips = [], set()
    for day in REF_WEEK:
        active = set()
        if (feed_dir / "calendar.txt").exists():
            cal = rd("calendar.txt")
            dow = pd.Timestamp(day).day_name().lower()
            active |= set(cal[(cal[dow] == "1") & (cal.start_date <= day) & (cal.end_date >= day)].service_id)
        if (feed_dir / "calendar_dates.txt").exists():
            cd = rd("calendar_dates.txt")
            cd = cd[cd.date == day]
            active |= set(cd[cd.exception_type == "1"].service_id)
            active -= set(cd[cd.exception_type == "2"].service_id)
        t = trips[trips.service_id.isin(active)]
        week_trips |= set(t.trip_id)
        s = st[st.trip_id.isin(t.trip_id)].drop_duplicates(["trip_id", "stop_id"])
        per_day.append(s.groupby("stop_id").size().rename(day))
    daily = pd.concat(per_day, axis=1).fillna(0)
    routes = rd("routes.txt").set_index("route_id")
    name = routes.route_long_name.fillna(routes.route_short_name)
    in_week = trips[trips.trip_id.isin(week_trips)]   # routes that actually run in the reference week
    served = (st[["trip_id", "stop_id"]].drop_duplicates().merge(in_week[["trip_id", "route_id"]])
              .assign(route=lambda d: d.route_id.map(name)).groupby("stop_id").route
              .agg(lambda r: " | ".join(sorted(set(r.dropna())))))
    return daily, served, trips, routes, name


summary, validation, layers = {}, [], {"houses": [], "stops": [], "hubs": [], "routes": [], "counties": [], "pantries": []}
pantries = pd.read_csv(GIS / "census" / "food_hub_candidates_geocoded.csv")

for cname, fips in COUNTIES.items():
    rng = np.random.default_rng(SEED + int(fips))
    cty = county_poly[county_poly.GEOID == fips]
    cgeom = cty.geometry.iloc[0]

    # ---- 1-2. block quotas -------------------------------------------------------------
    blk = blocks_all[blocks_all.COUNTYFP20 == fips[2:]].to_crs(CRS_M).sort_values("GEOID20").reset_index(drop=True)
    blk["bg"] = blk.GEOID20.str[:12]
    blk["occ_bg"] = blk.bg.map(acs.occ).fillna(0)
    pph = (blk.groupby("bg").POP20.transform("sum") / blk.occ_bg.replace(0, np.nan)).clip(lower=1).fillna(2.3)
    blk["w"] = np.minimum(blk.HOUSING20, blk.POP20 / pph).astype(float)     # estimated occupied units
    bgw = blk.groupby("bg").w.transform("sum")
    no_pop = bgw == 0                                   # block group with no populated housing block
    blk.loc[no_pop, "w"] = blk.loc[no_pop, "HOUSING20"].astype(float)
    bgw = blk.groupby("bg").w.transform("sum")
    blk["exp_occ"] = np.where(bgw > 0, blk.occ_bg * blk.w / bgw.replace(0, np.nan), 0.0)
    occ_total = float(acs[acs.cty == fips].occ.sum())
    assert set(acs[acs.cty == fips].index) == set(blk.bg), cname          # every block group matched both ways
    assert abs(blk.exp_occ.sum() - occ_total) < 1, (cname, blk.exp_occ.sum(), occ_total)
    blk["n"] = systematic_counts(blk.exp_occ.to_numpy() * SHARE, rng)
    n_target = int(blk.n.sum())

    # ---- 3. candidate buildings ---------------------------------------------------------
    fema = gpd.read_file(GIS / "usa_structures" / f"usa_structures_{cname.lower()}_{fips}.geojson",
                         columns=["OCC_CLS", "PRIM_OCC", "LONGITUDE", "LATITUDE", "SQMETERS"])
    non_home = fema[fema.OCC_CLS.isin(NON_HOME_CLS) | fema.PRIM_OCC.isin(EXCLUDE_OCC)][["geometry"]].to_crs(CRS_M)
    non_home["geometry"] = non_home.geometry.make_valid()
    fema = fema[(fema.OCC_CLS == "Residential") & ~fema.PRIM_OCC.isin(EXCLUDE_OCC)]
    fema = gpd.GeoDataFrame(fema[["PRIM_OCC", "SQMETERS"]],
                            geometry=gpd.points_from_xy(fema.LONGITUDE, fema.LATITUDE), crs=4326).to_crs(CRS_M)
    fema = gpd.sjoin(fema, blk[["GEOID20", "geometry"]], predicate="within").drop(columns="index_right")
    ms = gpd.read_file(GIS / "ms_buildings" / "usbuildings_v2" / f"usbuildings_v2_{cname.lower()}_{fips}.gpkg",
                       columns=["lon", "lat", "area_m2"])
    ms = ms[ms.area_m2 >= MS_AREA[0]]
    ms = gpd.GeoDataFrame(ms[["area_m2"]], geometry=gpd.points_from_xy(ms.lon, ms.lat), crs=4326).to_crs(CRS_M)
    ms = ms[~ms.index.isin(gpd.sjoin(ms, non_home, predicate="within").index)]      # not a barn, shop, school ...
    ms = gpd.sjoin(ms, blk[["GEOID20", "geometry"]], predicate="within").drop(columns="index_right")
    ms_big = ms[ms.area_m2 > MS_AREA[1]]
    ms = ms[ms.area_m2 <= MS_AREA[1]]
    roads = gpd.read_file(f"zip://{GIS / 'census' / f'tl_2024_{fips}_roads.zip'}").to_crs(CRS_M)
    local = roads[roads.MTFCC.isin(LOCAL_ROADS)]

    fema_by, ms_by = dict(tuple(fema.groupby("GEOID20"))), dict(tuple(ms.groupby("GEOID20")))
    big_by = dict(tuple(ms_big.groupby("GEOID20")))
    rows = []
    for b in blk[blk.n > 0].itertuples():
        need, cand = b.n, fema_by.get(b.GEOID20)
        if cand is not None:
            take = cand.iloc[rng.permutation(len(cand))[:need]]
            rows += [(b.GEOID20, p.x, p.y, "fema_residential", occ) for p, occ in zip(take.geometry, take.PRIM_OCC)]
            need -= len(take)
            multi = cand[cand.PRIM_OCC == "Multi - Family Dwelling"]
            if need > 0 and len(multi):                 # extra households live in the apartment buildings
                pick = multi.iloc[rng.integers(0, len(multi), need)]
                jit = rng.normal(0, 8, (need, 2))
                rows += [(b.GEOID20, p.x + j[0], p.y + j[1], "fema_multifamily_repeat", "Multi - Family Dwelling")
                         for p, j in zip(pick.geometry, jit)]
                need = 0
        if need > 0 and b.GEOID20 in ms_by:
            m = ms_by[b.GEOID20]
            used = np.array([(r[1], r[2]) for r in rows if r[0] == b.GEOID20]).reshape(-1, 2)
            mxy = np.c_[m.geometry.x, m.geometry.y]
            if len(used):                               # skip footprints of buildings already taken
                far = np.linalg.norm(mxy[:, None, :] - used[None, :, :], axis=2).min(axis=1) > 15
                mxy = mxy[far]
            sel = mxy[rng.permutation(len(mxy))[:need]]
            rows += [(b.GEOID20, x, y, "ms_footprint", "") for x, y in sel]
            need -= len(sel)
        if need > 0 and b.GEOID20 in big_by:            # apartment-sized buildings hold several households
            m = big_by[b.GEOID20]
            pick = m.iloc[rng.integers(0, len(m), need)]
            jit = rng.normal(0, 8, (need, 2))
            rows += [(b.GEOID20, p.x + j[0], p.y + j[1], "large_building_repeat", "") for p, j in zip(pick.geometry, jit)]
            need = 0
        if need > 0:
            seg = local[local.intersects(b.geometry)].geometry.intersection(b.geometry.buffer(15))
            seg = unary_union([g for g in seg if not g.is_empty])
            for _ in range(need):
                pt = None
                if not seg.is_empty and seg.length > 0:
                    for _try in range(30):              # set back from the centreline, on this block's side
                        q = seg.interpolate(rng.uniform(0, seg.length))
                        q = Point(q.x + rng.normal(0, 20), q.y + rng.normal(0, 20))
                        if b.geometry.contains(q):
                            pt = q
                            break
                if pt is not None:
                    rows.append((b.GEOID20, pt.x, pt.y, "road_point", ""))
                else:
                    q = random_points_in_poly(b.geometry, 1, rng)[0]
                    rows.append((b.GEOID20, q.x, q.y, "block_point", ""))

    h = pd.DataFrame(rows, columns=["block_geoid", "x", "y", "location_source", "building_type"])
    assert len(h) == n_target, (cname, len(h), n_target)
    h = gpd.GeoDataFrame(h, geometry=gpd.points_from_xy(h.x, h.y), crs=CRS_M)
    h.insert(0, "house_id", [f"{cname[:3].upper()}-{i:05d}" for i in range(1, len(h) + 1)])
    h.insert(1, "county", cname)
    h["bg_geoid"] = h.block_geoid.str[:12]
    h["bg_share_no_vehicle"] = (h.bg_geoid.map(acs.noveh / acs.hh.replace(0, np.nan))).round(4)

    # ---- bus stops and routes -----------------------------------------------------------
    feed = GIS / "transit" / GTFS[cname]
    daily, served, trips, routes, rname = weekday_trips(feed)
    s = pd.read_csv(feed / "stops.txt", dtype=str)
    s = gpd.GeoDataFrame(s[["stop_id", "stop_name"]], crs=4326,
                         geometry=gpd.points_from_xy(s.stop_lon.astype(float), s.stop_lat.astype(float))).to_crs(CRS_M)
    s = s[s.within(cgeom)].copy()
    s = s.join(daily, on="stop_id").fillna({d: 0 for d in REF_WEEK})
    s["weekday_trips_avg"] = s[REF_WEEK].mean(axis=1).round(1)
    s["weekday_trips_max"] = s[REF_WEEK].max(axis=1)
    s["service_days"] = (s[REF_WEEK] > 0).sum(axis=1)
    s["routes"] = s.stop_id.map(served).fillna("")
    s.insert(0, "county", cname)
    s = s.drop(columns=REF_WEEK).sort_values("weekday_trips_avg", ascending=False).reset_index(drop=True)
    old = pd.read_csv(GIS / "transit" / f"{cname.lower()}_stops_weekday_trips.csv", dtype={"stop_id": str})
    chk = s.merge(old[["stop_id", "avg_wkday"]], on="stop_id", how="outer")   # agree with the earlier independent count
    assert len(chk) == len(s) == len(old) and np.allclose(chk.weekday_trips_avg, chk.avg_wkday, atol=0.05), cname

    sh = pd.read_csv(feed / "shapes.txt")
    sh = sh.sort_values(["shape_id", "shape_pt_sequence"])
    sh["shape_id"] = sh.shape_id.astype(str)
    from shapely.geometry import LineString
    lines = sh.groupby("shape_id").apply(lambda d: LineString(zip(d.shape_pt_lon, d.shape_pt_lat)) if len(d) > 1 else None,
                                         include_groups=False).dropna()
    rt = trips.drop_duplicates("shape_id").set_index("shape_id").route_id.map(rname)
    r = gpd.GeoDataFrame({"route": rt.reindex(lines.index).to_numpy()}, geometry=lines.to_numpy(), crs=4326).to_crs(CRS_M)
    r = r.dropna(subset=["route"]).dissolve("route").reset_index()
    r["geometry"] = r.geometry.intersection(cgeom)
    r = r[~r.geometry.is_empty]
    r.insert(0, "county", cname)

    # ---- 4. hub --------------------------------------------------------------------------
    # centre of all occupied households: every candidate building carries its block's expected
    # households; blocks without candidates are represented by an interior point
    cnt = fema.groupby("GEOID20").size()
    exp = blk.set_index("GEOID20").exp_occ
    fw = fema.GEOID20.map(exp / cnt).to_numpy()
    rest = blk[(blk.exp_occ > 0) & ~blk.GEOID20.isin(cnt.index)]
    rp = rest.geometry.representative_point()
    pop_xy = np.r_[np.c_[fema.geometry.x, fema.geometry.y], np.c_[rp.x, rp.y]]
    pop_w = np.r_[fw, rest.exp_occ.to_numpy()]
    gm = geometric_median(pop_xy, pop_w)

    live = s[s.weekday_trips_avg > 0]                       # any weekday service in the reference week
    daily = s[s.service_days == 5].copy()                   # service on all five weekdays
    daily["d_centre"] = np.hypot(daily.geometry.x - gm[0], daily.geometry.y - gm[1])
    # stop locations: stop_ids that share a name and sit within 50 m are one place (e.g. two bays)
    daily["loc"] = daily.stop_name.str.strip().str.lower()
    first = daily.groupby("loc").geometry.transform("first")
    daily.loc[daily.geometry.distance(first) > 50, "loc"] += "#" + daily.stop_id
    daily["loc_trips"] = daily.groupby("loc").weekday_trips_avg.transform("sum")
    by_loc = daily.sort_values("weekday_trips_avg", ascending=False).drop_duplicates("loc")
    near = by_loc[by_loc.d_centre <= HUB_RADIUS_MI * MI]
    assert len(near), cname
    hub = near.sort_values(["loc_trips", "stop_id"], ascending=[False, True]).iloc[0]

    hxy = np.c_[h.geometry.x, h.geometry.y]
    dist = lambda g: np.linalg.norm(hxy - [g.x, g.y], axis=1) / MI
    d_hub, d_med = dist(hub.geometry), np.linalg.norm(hxy - gm, axis=1) / MI
    d_road, d_off, road_info = road_distances(roads, (hub.geometry.x, hub.geometry.y), hxy)
    d_road, d_off = d_road / MI, d_off / MI
    from scipy.spatial import cKDTree
    d_any, i_any = cKDTree(np.c_[live.geometry.x, live.geometry.y]).query(hxy)
    d_day = cKDTree(np.c_[daily.geometry.x, daily.geometry.y]).query(hxy)[0] / MI
    d_any = d_any / MI
    h["dist_to_hub_mi"] = d_hub.round(3)                    # straight line
    h["road_dist_to_hub_mi"] = d_road.round(3)              # shortest path over the road network
    h["dist_to_nearest_stop_mi"] = d_any.round(3)           # any weekday service
    h["nearest_stop_service_days"] = live.service_days.to_numpy()[i_any]
    h["dist_to_nearest_daily_stop_mi"] = d_day.round(3)     # service on all five weekdays

    def hub_row(kind, st, trips):
        return {"county": cname, "kind": kind, "name": st.stop_name, "stop_id": st.stop_id,
                "weekday_trips_avg": round(float(trips), 1), "geometry": st.geometry}
    hubs = gpd.GeoDataFrame([
        hub_row(f"hub (busiest daily bus stop location within {HUB_RADIUS_MI:g} mi of the centre of households)", hub, hub.loc_trips),
        {"county": cname, "kind": "centre of households (weighted geometric median)", "name": "", "stop_id": "",
         "weekday_trips_avg": np.nan, "geometry": Point(gm)}], crs=CRS_M)

    # ---- validation ----------------------------------------------------------------------
    v = pd.DataFrame({"acs_occupied": acs[acs.cty == fips].occ, "sampled": h.groupby("bg_geoid").size()}).fillna(0)
    v["acs_share"], v["sample_share"] = v.acs_occupied / v.acs_occupied.sum(), v.sampled / v.sampled.sum()
    v.insert(0, "county", cname)
    validation.append(v.reset_index(names="bg_geoid"))
    src = h.location_source.value_counts()
    q = lambda a: {"mean": round(float(a.mean()), 2),
                   **{k: round(float(np.percentile(a, p)), 2) for k, p in [("p25", 25), ("median", 50), ("p75", 75), ("p90", 90), ("max", 100)]}}
    within = lambda a, ks: {str(k): round(float((a <= k).mean()), 3) for k in ks}
    on_fema = src.reindex(["fema_residential", "fema_multifamily_repeat"]).fillna(0).sum()
    on_fp = on_fema + src.reindex(["ms_footprint", "large_building_repeat"]).fillna(0).sum()
    summary[cname] = {
        "fips": fips, "acs_occupied_households": int(occ_total), "houses_placed": n_target,
        "blocks_with_houses": int((blk.n > 0).sum()), "blocks_total": int(len(blk)),
        "location_source": {k: int(x) for k, x in src.items()},
        "share_on_fema_residential_building": round(float(on_fema / n_target), 4),
        "share_on_any_building_footprint": round(float(on_fp / n_target), 4),
        "fema_residential_candidates": int(len(fema)),
        "bg_share_correlation": round(float(np.corrcoef(v.acs_share, v.sample_share)[0, 1]), 4),
        "bg_share_max_abs_diff_pct_points": round(float((v.acs_share - v.sample_share).abs().max() * 100), 3),
        "bus_stops_in_county": int(len(s)), "bus_stops_any_weekday_service": int(len(live)),
        "bus_stops_daily_service": int(len(daily)),
        "bus_stops_by_service_days": {str(int(k)): int(x) for k, x in s.service_days.value_counts().sort_index().items()},
        "hub": {"rule": f"busiest daily bus stop location within {HUB_RADIUS_MI:g} mi of the centre of households",
                "stop_name": hub.stop_name, "stop_id": hub.stop_id, "weekday_trips_avg": round(float(hub.loc_trips), 1),
                "routes": " | ".join(sorted(set(" | ".join(daily[daily["loc"] == hub["loc"]].routes).split(" | ")) - {""})),
                "dist_from_centre_mi": round(float(hub.d_centre / MI), 2),
                "dist_house_to_hub_mi": q(d_hub), "share_within_mi_of_hub": within(d_hub, (2, 5, 10, 15, 20)),
                "road_dist_house_to_hub_mi": q(d_road), "share_within_road_mi_of_hub": within(d_road, (2, 5, 10, 15, 20)),
                "road_to_straight_ratio": round(float(d_road.sum() / d_hub.sum()), 3),
                "house_to_road_offset_mi": {"median": round(float(np.median(d_off)), 3), "max": round(float(d_off.max()), 2)},
                **road_info},
        "dist_house_to_centre_mi_mean": round(float(d_med.mean()), 2),
        "dist_house_to_nearest_stop_any_weekday_mi": q(d_any),
        "dist_house_to_nearest_daily_stop_mi": q(d_day),
        "share_within_mi_of_stop_any_weekday": within(d_any, (0.25, 0.5, 1, 2, 5, 10)),
        "share_within_mi_of_daily_stop": within(d_day, (0.25, 0.5, 1, 2, 5, 10)),
        "share_of_houses_whose_nearest_stop_is_part_week": round(float((h.nearest_stop_service_days < 5).mean()), 3),
    }
    p = pantries[pantries.county == cname]
    p = gpd.GeoDataFrame(p[["county", "name", "address_in", "source_url"]], geometry=gpd.points_from_xy(p.lon, p.lat), crs=4326)
    layers["houses"].append(h.drop(columns=["x", "y"]))
    layers["stops"].append(s)
    layers["hubs"].append(hubs)
    layers["routes"].append(r)
    layers["counties"].append(cty[["GEOID", "NAME", "geometry"]])
    layers["pantries"].append(p.to_crs(CRS_M))
    print(cname, json.dumps(summary[cname]))

gpkg = OUT / "three_counties.gpkg"
gpkg.unlink(missing_ok=True)
for name, parts in layers.items():
    g = pd.concat(parts, ignore_index=True).to_crs(4326)
    g.to_file(gpkg, layer=name, driver="GPKG")
    if name in ("houses", "stops", "hubs", "pantries"):
        d = pd.DataFrame(g.drop(columns="geometry"))
        d["lat"], d["lon"] = g.geometry.y.round(6), g.geometry.x.round(6)
        d.to_csv(OUT / f"{name}.csv", index=False)
pd.concat(validation).to_csv(ROOT / "results" / "gis_validation.csv", index=False)
(ROOT / "results" / "gis_summary.json").write_text(json.dumps(
    {"params": {"seed": SEED, "share": SHARE, "ref_week": REF_WEEK, "excluded_building_types": sorted(EXCLUDE_OCC),
                "ms_footprint_area_m2": MS_AREA, "hub_radius_mi": HUB_RADIUS_MI,
                "distances": "miles; straight line unless the name says road"}, "counties": summary}, indent=1))
print("saved", gpkg)
