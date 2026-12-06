"""Step 10 - Static (PNG) and interactive (HTML) maps of houses, bus stops and the launch hub.

Reads data/processed/gis/three_counties.gpkg (from step 9). Houses are coloured by road distance from the hub.
Writes maps/<county>_map.png (13.33 x 7.5 in, slide sized) and maps/<county>_map.html.
The basemap tiles need an internet connection; without one the static maps fall back to
the TIGER road network.
"""
import json
from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
GPKG = ROOT / "data" / "processed" / "gis" / "three_counties.gpkg"
GIS = ROOT / "data" / "raw" / "gis"
MAPS = ROOT / "maps"
MAPS.mkdir(exist_ok=True)
FIPS = {"Crawford": "42039", "Fayette": "42051", "Cameron": "42023"}
ZOOM_HALF_MI = 2.5
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"

# houses: one blue ramp, light (near) to dark (far) by road distance; transit charcoal; hub orange-red
BANDS = [5, 10, 20]                                         # road miles from the hub
BAND_LABELS = ["under 5 mi", "5 to 10 mi", "10 to 20 mi", "over 20 mi"]
C_BAND = ["#5b9bea", "#2f78d6", "#1c5cab", "#0d366b"]
C_STOP, C_HUB, C_INK, C_MUTED = "#30363d", "#d9480f", "#1b1f24", "#5c6570"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10, "savefig.dpi": 200})
HALO = [pe.withStroke(linewidth=2.4, foreground="white")]

L = {k: gpd.read_file(GPKG, layer=k) for k in ("houses", "stops", "hubs", "routes", "counties")}
L["houses"]["band"] = np.digitize(L["houses"].road_dist_to_hub_mi, BANDS)
import pyogrio
HAS_LANDS = "lands" in {n for n, _ in pyogrio.list_layers(GPKG)}       # written by step 11
if HAS_LANDS:
    L["lands"] = gpd.read_file(GPKG, layer="lands")
C_NOFLY, C_FOREST = "#8e3a8e", "#2b8a3e"
L["stops"] = L["stops"][L["stops"].service_days > 0]         # stops with no weekday service are not drawn


def stop_area(trips):
    """Marker area (points^2) for a stop; the same function is used on both panels."""
    return 9 + 1.5 * np.asarray(trips, float)


def draw(ax, d, lims, mi, house_s, zoomed):
    ax.set_xlim(lims[0], lims[1])
    ax.set_ylim(lims[2], lims[3])
    ax.set_aspect("equal")
    try:
        import contextily as cx
        cx.add_basemap(ax, crs=d["cty"].crs, source=ESRI, attribution=False)
    except Exception as e:                                  # offline: draw roads instead
        print("  basemap tiles unavailable:", e)
        d["roads"].plot(ax=ax, color="#c9ced6", lw=0.3, zorder=1)
    d["cty"].boundary.plot(ax=ax, color=C_INK, lw=1.0, zorder=2)
    if d["lands"] is not None:                              # land under everything else
        f, r = d["lands"][d["lands"].status == "state_forest"], d["lands"][d["lands"].status == "restricted"]
        if len(f):
            f.plot(ax=ax, facecolor=C_FOREST, alpha=0.10, edgecolor="none", zorder=2.2)
            f.boundary.plot(ax=ax, color=C_FOREST, lw=0.6, ls="--", zorder=2.3)
        if len(r):
            r.plot(ax=ax, facecolor=C_NOFLY, alpha=0.22, edgecolor="none", zorder=2.4)
            r.boundary.plot(ax=ax, color=C_NOFLY, lw=0.7, zorder=2.5)
    d["routes"].plot(ax=ax, color=C_STOP, lw=1.3 if zoomed else 0.9, alpha=0.6, zorder=4)
    h, s = d["houses"], d["stops"]
    for k in (3, 2, 1, 0):                                  # far houses first, so the dense near ones stay visible
        g = h[h.band == k].geometry
        ax.scatter(g.x, g.y, s=house_s, color=C_BAND[k], lw=0, zorder=5)
    part, on = s[s.service_days < 5], s[s.service_days == 5]
    k = 1.0 if zoomed else 0.3                              # smaller stops at county scale, so houses stay visible
    ax.scatter(part.geometry.x, part.geometry.y, s=(stop_area(part.weekday_trips_avg) + 6) * (k + 0.3), marker="D", facecolor="white",
               edgecolor=C_STOP, lw=1.0, zorder=7)
    ax.scatter(on.geometry.x, on.geometry.y, s=stop_area(on.weekday_trips_avg) * k, color=C_STOP, edgecolor="white",
               lw=0.5 if zoomed else 0.3, zorder=8)
    hub = d["hub"].geometry.iloc[0]
    ax.scatter([hub.x], [hub.y], s=380 if zoomed else 230, marker="*", color=C_HUB, edgecolor="white", lw=1.0, zorder=11)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for sp in ax.spines.values():
        sp.set_edgecolor("#9aa2ad")
        sp.set_linewidth(0.6)
    span = (lims[1] - lims[0]) / mi                          # scale bar, top-left corner
    bar = next(v for v in (10, 5, 2, 1, 0.5) if v <= span / 4)
    x0, y0 = lims[0] + 0.03 * (lims[1] - lims[0]), lims[3] - 0.045 * (lims[3] - lims[2])
    ax.plot([x0, x0 + bar * mi], [y0, y0], color=C_INK, lw=2.4, solid_capstyle="butt", zorder=14)
    ax.annotate(f"{bar:g} mi", (x0 + bar * mi, y0), xytext=(5, 0), textcoords="offset points", ha="left", va="center",
                fontsize=9, color=C_INK, zorder=14, path_effects=HALO)


def static_map(name):
    crs = "EPSG:3857"
    sel = lambda k: L[k][L[k].county == name].to_crs(crs)
    hubs = sel("hubs")
    houses, stops = sel("houses"), sel("stops")
    # Web Mercator stretches distances by 1/cos(latitude): one true mile in map units at this county
    mi = 1609.344 / np.cos(np.radians(L["hubs"][L["hubs"].county == name].geometry.y.mean()))
    d = {"cty": L["counties"][L["counties"].GEOID == FIPS[name]].to_crs(crs), "houses": houses, "stops": stops,
         "routes": sel("routes"), "lands": None, "hub": hubs[hubs.kind.str.startswith("hub")],
         "roads": gpd.read_file(f"zip://{GIS / 'census' / f'tl_2024_{FIPS[name]}_roads.zip'}").to_crs(crs)}
    if HAS_LANDS:
        ld = L["lands"][L["lands"].county == name].to_crs(crs)
        d["lands"] = ld.dissolve("status").reset_index()[["status", "geometry"]]
    x0, y0, x1, y1 = d["cty"].total_bounds
    pad = 0.035 * max(x1 - x0, y1 - y0)
    lims = [x0 - pad, x1 + pad, y0 - pad, y1 + pad]
    hub = d["hub"].geometry.iloc[0]
    r = ZOOM_HALF_MI * mi
    zl = [hub.x - r, hub.x + r, hub.y - r, hub.y + r]
    w_over_h = (lims[1] - lims[0]) / (lims[3] - lims[2])
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.33, 7.5), gridspec_kw={"width_ratios": [w_over_h, 1], "wspace": 0.03})
    draw(a, d, lims, mi, 3.6 if len(houses) > 1000 else 14, False)
    draw(b, d, zl, mi, 15, True)
    for ax in (a, b):
        ax.set_anchor("N")
    a.add_patch(Rectangle((zl[0], zl[2]), 2 * r, 2 * r, fill=False, ec=C_INK, lw=0.9, zorder=12))
    fig.suptitle(f"{name} County: households, bus stops and launch hub", x=0.012, y=0.975, ha="left", fontsize=16, fontweight="bold")
    a.set_title("Whole county", loc="left", pad=5, fontsize=11, color=C_MUTED)
    b.set_title("Around the hub (boxed area)", loc="left", pad=5, fontsize=11, color=C_MUTED)
    used = sorted(houses.band.unique())
    handles = [Line2D([], [], marker="*", ls="", color=C_HUB, markeredgecolor="white", markersize=18, label="Launch hub")]
    handles += [Line2D([], [], marker="o", ls="", color=C_BAND[k], markeredgecolor="none", markersize=6,
                       label=f"Household, {BAND_LABELS[k]} from hub by road") for k in used]
    handles += [Line2D([], [], marker="o", ls="", color=C_STOP, markeredgecolor="white", markersize=7,
                       label="Bus stop (larger = more weekday trips)")]
    if (stops.service_days < 5).any():
        handles += [Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=C_STOP, markersize=5.5,
                           markeredgewidth=1.1, label="Bus stop served on some weekdays only")]
    handles += [Line2D([], [], color=C_STOP, lw=1.5, alpha=0.7, label="Bus route")]
    if d["lands"] is not None:
        from matplotlib.colors import to_rgba
        from matplotlib.patches import Patch
        box = d["cty"].total_bounds
        shown = d["lands"].cx[lims[0]:lims[1], lims[2]:lims[3]].status.tolist()
        if "restricted" in shown:
            handles += [Patch(facecolor=to_rgba(C_NOFLY, 0.22), edgecolor=C_NOFLY, lw=0.8,
                              label="Restricted land: no drone launch, landing or overflight")]
        if "state_forest" in shown:
            handles += [Patch(facecolor=to_rgba(C_FOREST, 0.10), edgecolor=C_FOREST, lw=0.8, ls="--",
                              label="State forest (drones allowed)")]
    fig.subplots_adjust(left=0.012, right=0.988, top=0.905, bottom=0.14)
    fig.canvas.draw()
    low = min(a.get_position().y0, b.get_position().y0)     # legend sits just under the lower panel
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, low - 0.012),
               columnspacing=1.8, handletextpad=0.6, labelspacing=0.5)
    b.text(0.994, 0.006, "Basemap: Esri", transform=b.transAxes, ha="right", va="bottom", fontsize=6.5, color=C_MUTED, zorder=14, path_effects=HALO)
    out = MAPS / f"{name.lower()}_map.png"
    fig.savefig(out, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("saved", out)


def county_data(name, crs="EPSG:3857"):
    sel = lambda k: L[k][L[k].county == name].to_crs(crs)
    hubs = sel("hubs")
    d = {"cty": L["counties"][L["counties"].GEOID == FIPS[name]].to_crs(crs), "houses": sel("houses"), "stops": sel("stops"),
         "routes": sel("routes"), "lands": None, "hub": hubs[hubs.kind.str.startswith("hub")],
         "roads": gpd.read_file(f"zip://{GIS / 'census' / f'tl_2024_{FIPS[name]}_roads.zip'}").to_crs(crs)}
    if HAS_LANDS:
        d["lands"] = L["lands"][L["lands"].county == name].to_crs(crs).dissolve("status").reset_index()[["status", "geometry"]]
    mi = 1609.344 / np.cos(np.radians(L["hubs"][L["hubs"].county == name].geometry.y.mean()))
    x0, y0, x1, y1 = d["cty"].total_bounds
    pad = 0.035 * max(x1 - x0, y1 - y0)
    return d, mi, [x0 - pad, x1 + pad, y0 - pad, y1 + pad]


def legend_handles(ds):
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch
    used = sorted(set().union(*[set(d["houses"].band.unique()) for d in ds]))
    hs = [Line2D([], [], marker="*", ls="", color=C_HUB, markeredgecolor="white", markersize=16, label="Launch hub")]
    hs += [Line2D([], [], marker="o", ls="", color=C_BAND[k], markeredgecolor="none", markersize=6,
                  label=f"Household, {BAND_LABELS[k]} from hub by road") for k in used]
    hs += [Line2D([], [], marker="o", ls="", color=C_STOP, markeredgecolor="white", markersize=6, label="Bus stop (larger = more weekday trips)")]
    if any((d["stops"].service_days < 5).any() for d in ds):
        hs += [Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=C_STOP, markersize=5,
                      markeredgewidth=1.1, label="Bus stop served on some weekdays only")]
    hs += [Line2D([], [], color=C_STOP, lw=1.5, alpha=0.7, label="Bus route")]
    if HAS_LANDS:
        hs += [Patch(facecolor=to_rgba(C_NOFLY, 0.22), edgecolor=C_NOFLY, lw=0.8, label="Restricted land: no drone launch, landing or overflight"),
               Patch(facecolor=to_rgba(C_FOREST, 0.10), edgecolor=C_FOREST, lw=0.8, ls="--", label="State forest (drones allowed)")]
    return hs


def county_only_map(name):
    """One county, whole-county view only."""
    d, mi, lims = county_data(name)
    w_over_h = (lims[1] - lims[0]) / (lims[3] - lims[2])
    h_in = 6.0
    fig, ax = plt.subplots(figsize=(h_in * w_over_h, h_in))
    draw(ax, d, lims, mi, 3.6 if len(d["houses"]) > 1000 else 14, False)
    ax.set_title(f"{name} County", loc="left", fontsize=14, fontweight="bold", pad=8)
    ax.text(0.994, 0.006, "Basemap: Esri", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=C_MUTED, zorder=14, path_effects=HALO)
    ax.legend(handles=legend_handles([d]), loc="upper center", bbox_to_anchor=(0.5, -0.015), ncol=2 if w_over_h < 1.2 else 3,
               frameon=False, fontsize=9, columnspacing=1.5, handletextpad=0.5, labelspacing=0.45)
    out = MAPS / f"{name.lower()}_county_map.png"
    fig.savefig(out, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("saved", out)


def slide_map(names=("Cameron", "Crawford", "Fayette")):
    """All three counties side by side on one 16:9 slide. Panel widths follow each county's
    width-to-height ratio, so all three maps get the same height and fill the slide width.
    Each map has its own scale bar (the scales differ)."""
    parts = [(n, *county_data(n)) for n in names]
    ratios = [(l[1] - l[0]) / (l[3] - l[2]) for _, _, _, l in parts]
    W, H = 13.333, 7.5
    left, right, gap = 0.012, 0.988, 0.012
    usable = (right - left) - gap * (len(parts) - 1)
    panel_h_in = usable * W / sum(ratios)                  # equal height that makes the row exactly fill the width
    top = 0.885
    bottom = top - panel_h_in / H
    fig = plt.figure(figsize=(W, H))
    x = left
    for (n, d, mi, lims), r in zip(parts, ratios):
        w = usable * r / sum(ratios)
        ax = fig.add_axes([x, bottom, w, top - bottom])
        draw(ax, d, lims, mi, 2.2 if len(d["houses"]) > 1000 else 9, False)
        ax.set_title(f"{n} County", loc="left", fontsize=12, color=C_INK, fontweight="bold", pad=4)
        x += w + gap
    fig.legend(handles=legend_handles([p[1] for p in parts]), loc="upper center", bbox_to_anchor=(0.5, bottom - 0.02), ncol=4,
               frameon=False, fontsize=9.5, columnspacing=1.6, handletextpad=0.5, labelspacing=0.5)
    ax.text(0.994, 0.006, "Basemap: Esri", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=C_MUTED, zorder=14, path_effects=HALO)
    out = MAPS / "three_counties_slide.png"
    fig.savefig(out, facecolor="white", dpi=200, bbox_inches="tight", pad_inches=0.08)   # cropped: the slide title goes above it
    plt.close(fig)
    print("saved", out, "panel height", round(panel_h_in, 2), "in, ratios", [round(r, 2) for r in ratios])


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__NAME__ County: households, bus stops and launch hub</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<style>
 html,body,#map{height:100%;margin:0;font-family:-apple-system,"Helvetica Neue",Arial,sans-serif}
 .panel{background:#fff;padding:10px 12px;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.3);font-size:12.5px;line-height:1.6;max-width:300px;color:#1b1f24}
 .panel h1{font-size:14px;margin:0 0 4px}
 .k{display:flex;align-items:flex-start;gap:7px} .k .sw{margin-top:2px} .sw{width:16px;height:16px;display:inline-flex;align-items:center;justify-content:center;flex:none}
 .dot{border-radius:50%;display:inline-block;box-sizing:border-box}
</style></head><body><div id="map"></div><script>
const D = __DATA__;
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const map = L.map('map', {preferCanvas: true});
const esri = 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/';
const grey = L.layerGroup([L.tileLayer(esri + 'World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}', {maxNativeZoom: 16, maxZoom: 19, attribution: 'Esri, HERE, Garmin, &copy; OpenStreetMap contributors'}),
  L.tileLayer(esri + 'World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}', {maxNativeZoom: 16, maxZoom: 19})]).addTo(map);
const osm = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 19, attribution: '&copy; OpenStreetMap contributors'});
const county = L.geoJSON(D.county, {style: {color: '#1b1f24', weight: 1.5, fill: false}, interactive: false}).addTo(map);
const box = document.getElementById('map');
let touched = false, last = '';
['mousedown', 'wheel', 'touchstart', 'keydown'].forEach(e => box.addEventListener(e, () => { touched = true; }, {passive: true}));
const fit = () => { last = box.clientWidth + 'x' + box.clientHeight; map.invalidateSize(); map.fitBounds(county.getBounds(), {paddingTopLeft: [10, 10], paddingBottomRight: [box.clientWidth > 700 ? 300 : 10, 10]}); };
fit();
setInterval(() => { if (!touched && box.clientWidth && last !== box.clientWidth + 'x' + box.clientHeight) fit(); }, 400);  // refit until the reader takes over (also covers pages opened in a hidden tab)
const landStyle = f => f.properties.status === 'restricted' ? {color: '#8e3a8e', weight: 1, fillColor: '#8e3a8e', fillOpacity: 0.22} : {color: '#2b8a3e', weight: 1, dashArray: '4 3', fillColor: '#2b8a3e', fillOpacity: 0.10};
const lands = L.geoJSON(D.lands, {style: landStyle, onEachFeature: (f, l) => l.bindPopup('<b>' + esc(f.properties.name) + '</b><br>' + (f.properties.status === 'restricted' ? 'No drone launch or landing without permission. In this study drone routes go around it.' : 'State forest: drones allowed (commercial flights need an agreement).'))}).addTo(map);
const routes = L.geoJSON(D.routes, {style: {color: '#30363d', weight: 2.5, opacity: 0.55}, onEachFeature: (f, l) => l.bindPopup('Route: ' + esc(f.properties.route))}).addTo(map);
const houses = L.layerGroup(D.houses.map(h => L.circleMarker([h[0], h[1]], {radius: 3, stroke: false, fillColor: D.colors[h[2]], fillOpacity: 0.9})
  .bindPopup('To hub by road: <b>' + h[3].toFixed(1) + ' mi</b><br>Straight line: ' + h[4].toFixed(1) + ' mi' + (h.length > 5 ? '<br>' + (h[6] ? 'Drone flight (must cross the restricted land around this house): ' : 'Drone flight around restricted land: ') + h[5].toFixed(1) + ' mi' : '')))).addTo(map);
const stops = L.layerGroup(D.stops.map(s => { const daily = s[4] === 5;
  return L.circleMarker([s[0], s[1]], {radius: 3 + Math.sqrt(s[3]) * 0.9, color: daily ? '#fff' : '#30363d', weight: daily ? 1 : 2, fillColor: daily ? '#30363d' : '#fff', fillOpacity: 0.95})
  .bindPopup('<b>' + esc(s[2]) + '</b><br>Weekday trips: ' + s[3] + '<br>Weekdays with service: ' + s[4] + ' of 5'); })).addTo(map);
const star = '<svg width="34" height="34" viewBox="0 0 24 24"><path d="M12 1.5l3.1 6.6 7.2.9-5.3 5 1.4 7.1L12 17.6 5.6 21.1 7 14 1.7 9l7.2-.9z" fill="#d9480f" stroke="#fff" stroke-width="1.2"/></svg>';
const hub = L.marker(D.hub.ll, {zIndexOffset: 1000, icon: L.divIcon({className: '', iconSize: [34, 34], html: star})})
  .bindPopup('<b>Launch hub</b><br>' + esc(D.hub.name) + '<br>Weekday trips (all bays at this stop): ' + D.hub.trips).addTo(map);
L.control.layers({'Light grey': grey, 'Street map': osm}, {'Households': houses, 'Bus stops': stops, 'Bus routes': routes, 'Launch hub': hub, 'Restricted land and state forest': lands}, {collapsed: true}).addTo(map);
map.on('overlayadd', () => { lands.bringToBack(); stops.eachLayer(l => l.bringToFront()); });   // keep land under the points
const info = L.control({position: 'bottomright'});
info.onAdd = () => { const d = L.DomUtil.create('div', 'panel'); d.innerHTML = '<h1>' + D.name + ' County</h1>' +
 '<div class="k"><span class="sw"><svg width="16" height="16" viewBox="0 0 24 24"><path d="M12 1.5l3.1 6.6 7.2.9-5.3 5 1.4 7.1L12 17.6 5.6 21.1 7 14 1.7 9l7.2-.9z" fill="#d9480f"/></svg></span>Launch hub</div>' +
 D.used.map(k => '<div class="k"><span class="sw"><span class="dot" style="width:9px;height:9px;background:' + D.colors[k] + '"></span></span>Household, ' + D.labels[k] + ' by road</div>').join('') +
 '<div class="k"><span class="sw"><span class="dot" style="width:11px;height:11px;background:#30363d"></span></span>Bus stop (larger = more trips)</div>' +
 (D.some ? '<div class="k"><span class="sw"><span class="dot" style="width:10px;height:10px;border:2.5px solid #30363d"></span></span>Bus stop, some weekdays only</div>' : '') +
 '<div class="k"><span class="sw"><span style="width:16px;height:3px;background:#30363d;opacity:.6"></span></span>Bus route</div>' +
 (D.lands.features.length ? '<div class="k"><span class="sw"><span style="width:14px;height:11px;background:rgba(142,58,142,.22);border:1px solid #8e3a8e"></span></span>No drone launch or landing without permission (game lands, state parks, wild areas); drone routes go around</div>' : '') +
 (D.hasForest ? '<div class="k"><span class="sw"><span style="width:14px;height:11px;background:rgba(43,138,62,.10);border:1px dashed #2b8a3e"></span></span>State forest (drones allowed)</div>' : ''); return d; };
info.addTo(map);
L.control.scale({imperial: true, metric: false}).addTo(map);
</script></body></html>
"""


def interactive_map(name):
    sel = lambda k: L[k][L[k].county == name]
    h, s, hubs = sel("houses"), sel("stops"), sel("hubs")
    hub = hubs[hubs.kind.str.startswith("hub")].iloc[0]
    routes = sel("routes")[["route", "geometry"]].copy()
    routes["geometry"] = routes.geometry.simplify(0.00005)
    cty = L["counties"][L["counties"].GEOID == FIPS[name]][["geometry"]].copy()
    cty["geometry"] = cty.geometry.simplify(0.0002)
    empty = {"type": "FeatureCollection", "features": []}
    lands, extra = empty, [[] for _ in range(len(h))]
    if HAS_LANDS:
        ld = sel("lands")
        ld = ld[ld.intersects(L["counties"][L["counties"].GEOID == FIPS[name]].geometry.iloc[0].buffer(0.03))]
        ld = ld.dissolve(["status", "name"]).reset_index()[["status", "name", "geometry"]]
        import shapely
        ld["geometry"] = shapely.set_precision(ld.geometry.simplify(0.0002).values, 1e-5)
        ld = ld[~ld.geometry.is_empty]
        ld = ld.sort_values("status", ascending=False)       # forest first, restricted drawn on top
        lands = json.loads(ld.to_json())
        extra = [[a, int(b)] for a, b in zip(h.drone_dist_to_hub_mi.round(1), h.only_reachable_over_restricted_land)]
    data = {
        "lands": lands, "hasForest": any(f["properties"]["status"] == "state_forest" for f in lands["features"]),
        "name": name, "colors": C_BAND, "labels": BAND_LABELS, "used": sorted(int(k) for k in h.band.unique()),
        "some": int((s.service_days < 5).sum()),
        "county": json.loads(cty.to_json()), "routes": json.loads(routes.to_json()),
        "houses": [[round(g.y, 5), round(g.x, 5), int(k), a, b, *e] for g, k, a, b, e in
                   zip(h.geometry, h.band, h.road_dist_to_hub_mi.round(1), h.dist_to_hub_mi.round(1), extra)],
        "stops": [[round(g.y, 6), round(g.x, 6), n, t, int(dd)] for g, n, t, dd in
                  zip(s.geometry, s.stop_name, s.weekday_trips_avg, s.service_days)],
        "hub": {"ll": [round(hub.geometry.y, 6), round(hub.geometry.x, 6)], "name": hub["name"].title() if hub["name"].isupper() else hub["name"],
                "trips": hub.weekday_trips_avg},
    }
    out = MAPS / f"{name.lower()}_map.html"
    out.write_text(HTML.replace("__NAME__", name).replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))
    print("saved", out, f"{out.stat().st_size / 1e6:.2f} MB")


for county in FIPS:
    static_map(county)
    interactive_map(county)
    county_only_map(county)
slide_map()
