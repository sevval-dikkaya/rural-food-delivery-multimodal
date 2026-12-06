"""Step 11 - Land where drones may not launch or land, and drone flight distances that go around it.

Run after step 9 and before step 10. Adds to data/processed/gis/three_counties.gpkg:
  layer "lands"   polygons, column `status`:
                  "restricted"   State Game Lands, State Parks, State Forest Wild and Natural Areas
                  "state_forest" other State Forest land (drones allowed; shown for reference)
and to the houses layer and houses.csv:
  in_restricted_land              the house point is inside restricted land
  only_reachable_over_restricted_land   inside it, or in a pocket fully surrounded by it; the drone
                                  distance for these houses is the straight line, or a path that
                                  goes around all other restricted land and crosses only the block
                                  that surrounds the house
  flight_crosses_restricted_land  the straight line from the hub crosses restricted land
  drone_dist_to_hub_mi            shortest flight from the hub that does not pass over restricted land
  drone_dist_to_nearest_stop_mi   same, from the best bus stop with any weekday service
  drone_dist_to_nearest_daily_stop_mi   same, from the best stop served on all five weekdays
Flight paths are shortest paths in a visibility graph built on the corners of the restricted
polygons. A house inside restricted land is reached by entering only the polygon it stands in.
Sources: PASDA map services of the PA Game Commission and PA DCNR (see README).
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "gis" / "lands"
OUT = ROOT / "data" / "processed" / "gis"
GPKG = OUT / "three_counties.gpkg"
RAW.mkdir(parents=True, exist_ok=True)
CRS_M, MI = "EPSG:26917", 1609.344
PASDA = "https://mapservices.pasda.psu.edu/server/rest/services/pasda/"
LAYERS = {"game_lands": "PennsylvaniaGameCommission/MapServer/4", "state_park": "DCNR/MapServer/8",
          "state_forest": "DCNR/MapServer/6", "wild_natural": "DCNR/MapServer/9"}
RESTRICTED = ["game_lands", "state_park", "wild_natural"]
PAD_DEG = 0.05        # fetch land this far beyond the county's bounding box (about 3 miles)
SHRINK_M = 2          # obstacles are drawn this much inside the true boundary, so that
SIMPLIFY_M = 1.5      # simplifying them never swallows a house standing just outside
CLOSE_M = 10          # gaps between restricted parcels narrower than 20 m are treated as closed
CLEAR_M = 1           # path corners sit this far outside the obstacle

def fetch(kind, county, box):
    f = RAW / f"{kind}_{county.lower()}.geojson"
    if not f.exists():
        feats, off = [], 0
        while True:
            q = urllib.parse.urlencode({"where": "1=1", "geometry": ",".join(f"{v:.5f}" for v in box),
                 "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
                 "outFields": "*", "outSR": 4326, "f": "geojson", "resultOffset": off, "resultRecordCount": 500})
            page = json.load(urllib.request.urlopen(f"{PASDA}{LAYERS[kind]}/query?{q}", timeout=180)).get("features", [])
            feats += page
            if len(page) < 500:
                break
            off += 500
        f.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    g = gpd.read_file(f)
    return g if len(g) else gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=4326)



def label(kind, r):
    if kind == "game_lands":
        return f"State Game Lands {int(r.SGL)}"
    if kind == "state_park":
        return f"{r.PARK_NAME} State Park"
    if kind == "wild_natural":
        owner = str(r.StParkName).strip() if "State Park" in str(r.SF_Name) else f"{r.SF_Name} State Forest"
        kind_word = "" if "Area" in str(r.WnaName).replace("Restricted Area", "") else f"{r.WnaType}: "
        return f"{kind_word}{r.WnaName} ({owner})"
    return f"{r.SF_Name} State Forest"


def visible(a, b, obstacle):
    """True where the straight segment a[i] -> b[i] does not pass over the obstacle."""
    out = np.ones(len(a), bool)
    for i in range(0, len(a), 500_000):
        seg = shapely.linestrings(np.stack([a[i:i + 500_000], b[i:i + 500_000]], axis=1))
        out[i:i + 500_000] = ~shapely.intersects(obstacle, seg)
    return out


def detour_distances(sources, targets, obstacle, corners, inside):
    """Shortest distance (m) from the best of `sources` to each target without crossing `obstacle`.

    Visibility graph: nodes are the sources and the obstacle corners; a target joins every node
    it can see. `inside` maps a target index to the smaller obstacle used for that target (the
    polygon it stands in is left out). Returns (distance, flag: the straight line from the nearest source crosses the obstacle).
    """
    nodes = np.r_[sources, corners]
    ns, n = len(sources), len(sources) + len(corners)
    i, j = np.triu_indices(n, 1)
    keep = j >= ns                                       # source-to-source links are never useful
    i, j = i[keep], j[keep]
    ok = visible(nodes[i], nodes[j], obstacle)
    i, j = i[ok], j[ok]
    w = np.hypot(*(nodes[i] - nodes[j]).T)
    g = coo_matrix((w, (i, j)), shape=(n, n)).tocsr()
    d_node = dijkstra(g, directed=False, indices=np.arange(ns), min_only=True)
    from scipy.spatial import cKDTree
    d0, k0 = cKDTree(sources).query(targets)             # nearest source in a straight line
    clear = visible(sources[k0], targets, obstacle)
    for t, obs in inside.items():
        clear[t] = not shapely.intersects(obs, shapely.linestrings([sources[k0[t]], targets[t]]))
    dist = np.where(clear, d0, np.inf)
    for t in np.flatnonzero(~clear):                     # only these need the graph
        obs = inside.get(t, obstacle)
        tt = np.repeat(targets[t][None], n, 0)
        see = visible(tt, nodes, obs) & np.isfinite(d_node)
        if see.any():
            dist[t] = (d_node[see] + np.hypot(*(nodes[see] - targets[t]).T)).min()
    assert np.isfinite(dist).all()
    crosses = ~visible(sources[k0], targets, obstacle)   # against the full obstacle, enclosed houses included
    return dist, crosses


cty = gpd.read_file(GPKG, layer="counties")
houses = gpd.read_file(GPKG, layer="houses")
stops = gpd.read_file(GPKG, layer="stops")
hubs = gpd.read_file(GPKG, layer="hubs")
NEW = ["in_restricted_land", "only_reachable_over_restricted_land", "flight_crosses_restricted_land", "drone_dist_to_hub_mi",
       "drone_dist_to_nearest_stop_mi", "drone_dist_to_nearest_daily_stop_mi"]
houses = houses.drop(columns=[c for c in NEW if c in houses.columns])
land_parts, summary = [], {}

for _, c in cty.iterrows():
    name = c.NAME
    b = c.geometry.bounds
    box = (b[0] - PAD_DEG, b[1] - PAD_DEG, b[2] + PAD_DEG, b[3] + PAD_DEG)
    parts = []
    for kind in LAYERS:
        g = fetch(kind, name, box)
        if len(g):
            g = gpd.GeoDataFrame({"kind": kind, "name": [label(kind, r) for r in g.itertuples()]},
                                 geometry=g.geometry.make_valid(), crs=4326)
            parts.append(g)
    land = pd.concat(parts, ignore_index=True).to_crs(CRS_M)
    land["geometry"] = land.geometry.buffer(0)
    restricted = land[land.kind.isin(RESTRICTED)]
    R = shapely.unary_union(restricted.geometry.values)
    forest = land[land.kind == "state_forest"].copy()
    forest["geometry"] = forest.geometry.difference(R)   # forest land that is not a park, game land or wild area
    forest = forest[~forest.geometry.is_empty & (forest.geometry.area > 1)]
    out = pd.concat([restricted.assign(status="restricted"), forest.assign(status="state_forest")], ignore_index=True)
    out.insert(0, "county", name)
    land_parts.append(out)

    h = houses[houses.county == name].to_crs(CRS_M)
    hxy = np.c_[h.geometry.x, h.geometry.y]
    hub = hubs[(hubs.county == name) & hubs.kind.str.startswith("hub")].to_crs(CRS_M).geometry.iloc[0]
    st = stops[stops.county == name].to_crs(CRS_M)
    sxy = lambda d: np.c_[d.geometry.x, d.geometry.y]
    inside_raw = shapely.contains_xy(R, hxy[:, 0], hxy[:, 1])

    closed = shapely.buffer(shapely.buffer(R, CLOSE_M), -CLOSE_M)        # slits narrower than 2 x CLOSE_M are not flyable gaps
    obstacle = shapely.simplify(shapely.buffer(closed, -SHRINK_M), SIMPLIFY_M)
    n_raw, n_obs = len(shapely.get_parts(R)), len(shapely.get_parts(obstacle))
    print(f"  {name}: {n_raw} restricted blocks, {n_obs} after shrinking (extra parts mean a neck under {2 * SHRINK_M} m was opened)")
    shapely.prepare(obstacle)
    ring = shapely.buffer(obstacle, CLEAR_M, join_style="mitre", mitre_limit=2)
    corners = np.unique(np.round(shapely.get_coordinates(ring), 1), axis=0)
    corners = corners[~shapely.contains_xy(obstacle, corners[:, 0], corners[:, 1])]
    polys = list(obstacle.geoms) if obstacle.geom_type == "MultiPolygon" else [obstacle]
    # houses inside restricted land, or in a pocket fully surrounded by it (e.g. the pocket between
    # State Game Lands 51 and Ohiopyle State Park), can only be reached over it: for them the surrounding polygon is left out
    filled = [shapely.Polygon(q.exterior) for q in polys]
    inside = {}
    for t in np.flatnonzero(shapely.contains_xy(shapely.unary_union(filled), hxy[:, 0], hxy[:, 1])):
        pt = shapely.Point(hxy[t])
        inside[int(t)] = shapely.unary_union([q for q, f in zip(polys, filled) if not f.contains(pt)])
    for src in (np.array([[hub.x, hub.y]]), sxy(st[st.service_days > 0]), sxy(st[st.service_days == 5])):
        assert not shapely.contains_xy(obstacle, src[:, 0], src[:, 1]).any(), name     # no launch point on restricted land

    d_hub, cross_hub = detour_distances(np.array([[hub.x, hub.y]]), hxy, obstacle, corners, inside)
    d_any, _ = detour_distances(sxy(st[st.service_days > 0]), hxy, obstacle, corners, inside)
    d_day, _ = detour_distances(sxy(st[st.service_days == 5]), hxy, obstacle, corners, inside)
    straight = np.hypot(hxy[:, 0] - hub.x, hxy[:, 1] - hub.y)
    assert (d_hub >= straight - 0.01).all()
    idx = h.index
    houses.loc[idx, "in_restricted_land"] = inside_raw
    only_over = np.zeros(len(h), bool)
    only_over[list(inside)] = True
    houses.loc[idx, "only_reachable_over_restricted_land"] = only_over | inside_raw
    houses.loc[idx, "flight_crosses_restricted_land"] = cross_hub
    houses.loc[idx, "drone_dist_to_hub_mi"] = (d_hub / MI).round(3)
    houses.loc[idx, "drone_dist_to_nearest_stop_mi"] = (d_any / MI).round(3)
    houses.loc[idx, "drone_dist_to_nearest_daily_stop_mi"] = (d_day / MI).round(3)

    cg = cty.to_crs(CRS_M).geometry[c.name]
    extra = d_hub - straight
    near = straight <= 10 * MI
    summary[name] = {
        "restricted_share_of_county_area": round(float(R.intersection(cg).area / cg.area), 4),
        "other_state_forest_share_of_county_area": round(float(shapely.unary_union(forest.geometry.values).intersection(cg).area / cg.area), 4) if len(forest) else 0.0,
        "houses_in_restricted_land": int(inside_raw.sum()),
        "houses_only_reachable_over_restricted_land": int((only_over | inside_raw).sum()),
        "houses_whose_straight_flight_from_hub_crosses": int((cross_hub).sum()),
        "same_within_10_straight_miles_of_hub": int((cross_hub & near).sum()),
        "houses_within_10_straight_miles_of_hub": int(near.sum()),
        "mean_drone_dist_to_hub_mi": round(float(d_hub.mean() / MI), 2), "mean_straight_dist_to_hub_mi": round(float(straight.mean() / MI), 2),
        "mean_extra_mi_for_houses_that_detour": round(float(extra[cross_hub].mean() / MI), 2) if (cross_hub).any() else 0.0,
        "max_extra_mi": round(float(extra.max() / MI), 2),
        "houses_within_10_mi_straight_but_not_by_detour": int((near & (d_hub > 10 * MI)).sum()),
        "mean_drone_dist_to_nearest_stop_mi": round(float(d_any.mean() / MI), 2),
        "mean_drone_dist_to_nearest_daily_stop_mi": round(float(d_day.mean() / MI), 2),
        "obstacle_corners": int(len(corners)),
    }
    print(name, json.dumps(summary[name]))

for c in ("in_restricted_land", "only_reachable_over_restricted_land", "flight_crosses_restricted_land"):
    houses[c] = houses[c].astype(bool)
lands = pd.concat(land_parts, ignore_index=True).to_crs(4326)
lands.to_file(GPKG, layer="lands", driver="GPKG")
houses.to_file(GPKG, layer="houses", driver="GPKG")
d = pd.DataFrame(houses.drop(columns="geometry"))
d["lat"], d["lon"] = houses.geometry.y.round(6), houses.geometry.x.round(6)
d.to_csv(OUT / "houses.csv", index=False)
f = ROOT / "results" / "gis_summary.json"
js = json.loads(f.read_text())
js["restricted_land"] = {"restricted_kinds": RESTRICTED, "rule": "drones may not be launched from, landed on or operated from State Game Lands, State Parks or State Forest Wild and Natural Areas without permission; overflight is not clearly banned, but this study routes flights around them (project assumption); other State Forest land is treated as flyable",
                         "shrink_m": SHRINK_M, "counties": summary}
f.write_text(json.dumps(js, indent=1))
print("saved", GPKG)
