"""Step 27 - Sensitivity of costs and of the suggested approach to the cost items and main assumptions (run after
steps 12-20 of a scenario, e.g. MODES_SCENARIO=base2_s20 python 27_cost_sensitivity.py [--county Crawford] [--plot]).

One at a time (OAT): each item moves to a low and a high value with everything else at the scenario's settings.
Values: the cost sheet's Low and High columns (data/raw/params/Modal_Cost_Parameters_PA_2026.xlsx) where it has the
item; otherwise the range stated in ITEMS (our assumptions, e.g. drone price -50% / +100%). For every setting the same
code as steps 12-20 re-runs every chain and every option that serves (almost) everyone - van alone, van + drones (each
size), hub drones + vans or van + drones, bus chains + vans - including the internal choices (launch radius, robot
radius, staffing), and the suggested approach (cheapest option serving >= 99%) is chosen again.
Three settings add manual work the base model leaves out (the bus driver or an attendant handling boxes, a hub worker
loading hub drones), and two combine changes (drones pessimistic; the base model's settings, as a check).
Switching values: for drone capital cost, drop time, driver wage and remote supervisor wage, a grid of values shows
where the suggested option changes.

Writes results/modes_<scenario>/sensitivity_options.csv (every option, every setting), sensitivity_oat.csv (suggested
option per setting) and figures/<scenario>/fig20_sensitivity_tornado.png, fig21_switching.png.
"""
import argparse
import re
import importlib.util
import math
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

import modes_common as mc
from modes_common import (BUS, BUS_DRONE, COMMON, COUNTIES, DRONE, DRONES, FIG_DIR, OUT, REMOTE, ROBOT, SCENARIO,
                          STAFFING_DRONE, VAN, VAN_DRONE, houses)
from params_excel import BENEFITS, excel_params

SCN_NAME = {"base2_s20": "Base2 v2"}.get(SCENARIO, SCENARIO)     # name used in labels

HERE = Path(__file__).resolve().parent
XL, XB, XH = excel_params("Low"), excel_params("Base"), excel_params("High")
K_VAN = "Van – gasoline (Ford Transit cargo)"
K_POD = "Pod (Clevon 1 / Nuro R3 class)"
K_DRIVER = ("Vans – all", "Driver wage (PA light-truck drivers)")
K_REMOTE = ("Remote supervision", "Remote supervisor wage")
K_HUBW = ("Parcel hub (staffed)", "Operator wage")
K_BEN = ("Labor – all", "Benefits multiplier (wage → employer cost)")
K_HAND = ("Handoff (any manual)", "Handling time per delivery")
K_FEE = ("Bus", "p_assistance (fee per delivery for spare bus space)")
HAND_S = VAN["load_s_per_box"]                 # cost sheet handling time per box (20 s)


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


dhm, vanm, vdm = load("12_mode_drone_hub"), load("13_mode_van"), load("15_mode_van_drones")
bdm, brm = load("17_mode_bus_drones"), load("19_mode_bus_robots")

# one road network per county, with its shortest-path matrices memoised (the costly part of every re-run)
_NETS = {}


def cached_net(county):
    if county not in _NETS:
        net = mc.RoadNet(county)
        cache, orig = {}, net.matrices

        def matrices(nodes, _orig=orig, _cache=cache):
            key = np.asarray(nodes, dtype=np.int64).tobytes()
            if key not in _cache:
                _cache[key] = _orig(nodes)
            return _cache[key]

        net.matrices = matrices
        _NETS[county] = net
    return _NETS[county]


for _m in (vanm, vdm, brm):
    _m.RoadNet = cached_net
STAFFING_DRONE.setdefault("1 op : 10 drones", 10)     # so that step 12 also reports the 1 : 10 ratio

# extra manual work (not in the base model), switched on by three settings
EXTRA = dict(bus_driver_box=False, attendant=False, hub_box=False)


# ------------------------------------------------------------------ settings
def wage(key, col):
    return {"Low": XL, "Base": XB, "High": XH}[col][key]


def ratio_label(n):
    return "1 op : 1 drone" if n == 1 else f"1 op : {n:g} drones"


def ch_remote_wage(w):
    return [(REMOTE, "wage", w * BENEFITS), (DRONE, "wage_op", w * BENEFITS)]


def ch_benefits(b):
    return [(VAN, "wage_driver", XB[K_DRIVER] * b), (REMOTE, "wage", XB[K_REMOTE] * b),
            (DRONE, "wage_op", XB[K_REMOTE] * b), (ROBOT, "wage_handoff", XB[K_HUBW] * b)]


def ch_handling(s):
    return [(vanm, "LOAD", s / 60), (vdm, "LOAD", s / 60), (ROBOT, "handoff_s", s), (VAN, "load_s_per_box", s)]


def ch_ratio(n):
    return [(REMOTE, "veh_per_remote", n), (VAN, "veh_per_remote", n)]


def ch_drone_price(m):
    return [(DRONES[k], "price", DRONES[k]["price"] * m) for k in DRONES]


def ch_docks(n):
    return [(BUS_DRONE, "docks_per_bus", {k: n for k in BUS_DRONE["docks_per_bus"]})]


def ch_dpv(low_mid, high):
    return [(VAN_DRONE, "drones_per_van", {"LOW": low_mid, "MID": low_mid, "HIGH": high})]


def item(group, name, unit, base_txt, low, high):
    """low / high: (value text, list of changes) or None."""
    return dict(group=group, item=name, unit=unit, base=base_txt, low=low, high=high)


def xl_pair(key, fmt, changes):
    return ((fmt(XL[key]), changes(XL[key])), (fmt(XH[key]), changes(XH[key])))


SUPN = REMOTE["veh_per_remote"]
G1, G2, G3 = "Cost sheet item (Low / High)", "Our assumption (range shown)", "Manual work not in the base model"
ITEMS = [
    item(G1, "Van purchase price", "$", f"${VAN['price']:,.0f}",
         *xl_pair((K_VAN, "Purchase price"), lambda v: f"${v:,.0f}", lambda v: [(VAN, "price", v)])),
    item(G1, "Van fuel economy", "mpg", f"{VAN['mpg']:g} mpg",
         *xl_pair((K_VAN, "Fuel economy"), lambda v: f"{v:g} mpg", lambda v: [(VAN, "mpg", v)])),
    item(G1, "Van maintenance", "$/mi", f"${VAN['maint_usd_mi']:.3f}/mi",
         *xl_pair((K_VAN, "Maintenance"), lambda v: f"${v:.3f}/mi", lambda v: [(VAN, "maint_usd_mi", v)])),
    item(G1, "Van lifetime", "engine h", f"{VAN['engine_h']:,.0f} h",
         *xl_pair(("Vans – all", "Expected engine hours (lifetime)"), lambda v: f"{v:,.0f} h",
                  lambda v: [(VAN, "engine_h", v)])),
    item(G1, "Gasoline price", "$/gal", f"${VAN['fuel_usd_gal']:.2f}/gal",
         *xl_pair(("Energy", "Gasoline, PA regular"), lambda v: f"${v:.2f}/gal", lambda v: [(VAN, "fuel_usd_gal", v)])),
    item(G1, "Driver wage", "$/h before benefits", f"${XB[K_DRIVER]:.2f}/h",
         *xl_pair(K_DRIVER, lambda v: f"${v:.2f}/h", lambda v: [(VAN, "wage_driver", v * BENEFITS)])),
    item(G1, "Benefits multiplier (all wages)", "×", f"{BENEFITS:g}",
         *xl_pair(K_BEN, lambda v: f"{v:g}", ch_benefits)),
    item(G1, "Remote operator / supervisor wage", "$/h before benefits", f"${XB[K_REMOTE]:.2f}/h",
         *xl_pair(K_REMOTE, lambda v: f"${v:.2f}/h", ch_remote_wage)),
    item(G1, "Vehicles per remote supervisor", "count", f"1 : {SUPN:g}",
         ("1 : 5 (sheet Base)", ch_ratio(5)), ("1 : 10 (sheet High)", ch_ratio(10))),
    item(G1, "Electricity price", "$/kWh", f"${COMMON['elec_usd_kwh']:.4f}/kWh",
         *xl_pair(("Energy", "Electricity for charging"), lambda v: f"${v:.4f}/kWh",
                  lambda v: [(COMMON, "elec_usd_kwh", v)])),
    item(G1, "Handling time per box", "s", f"{HAND_S:g} s", *xl_pair(K_HAND, lambda v: f"{v:g} s", ch_handling)),
    item(G1, "Hub worker wage (robot hand-off)", "$/h before benefits", f"${XB[K_HUBW]:.2f}/h",
         *xl_pair(K_HUBW, lambda v: f"${v:.2f}/h", lambda v: [(ROBOT, "wage_handoff", v * BENEFITS)])),
    item(G1, "Ground robot (pod) price", "$", f"${ROBOT['price']:,.0f}",
         *xl_pair((K_POD, "Purchase price"), lambda v: f"${v:,.0f}", lambda v: [(ROBOT, "price", v)])),
    item(G1, "Ground robot energy use", "kWh/mi", f"{ROBOT['kwh_mi']:g} kWh/mi",
         *xl_pair((K_POD, "Energy use"), lambda v: f"{v:g} kWh/mi", lambda v: [(ROBOT, "kwh_mi", v)])),
    item(G1, "Ground robot maintenance", "$/mi", f"${ROBOT['maint_usd_mi']:.3f}/mi",
         *xl_pair((K_POD, "Maintenance"), lambda v: f"${v:.3f}/mi", lambda v: [(ROBOT, "maint_usd_mi", v)])),
    item(G1, "Ground robot lifetime", "h", f"{ROBOT['life_h']:,.0f} h",
         *xl_pair((K_POD, "Lifetime hours"), lambda v: f"{v:,.0f} h", lambda v: [(ROBOT, "life_h", v)])),
    item(G1, "Boxes per ground robot trip", "boxes", f"{ROBOT['boxes']}",
         *xl_pair((K_POD, "Deliveries per trip (n_assistances)"), lambda v: f"{int(v)}",
                  lambda v: [(ROBOT, "boxes", int(v))])),
    item(G1, "Transit fee per box", "$", f"${BUS['fee']:.2f}",
         ("$0 (free)", [(BUS, "fee", 0.0)]), (f"${XB[K_FEE]:.2f} (sheet Base)", [(BUS, "fee", XB[K_FEE])])),
    item(G2, "Drone purchase price", "$", "LOW $7,500 · MID $29,000 · HIGH $25,278",
         ("−50%", ch_drone_price(0.5)), ("+100%", ch_drone_price(2.0))),
    item(G2, "Drone lifetime", "flight h", f"{DRONE['H_life']:,.0f} h",
         ("1,000 h", [(DRONE, "H_life", 1000.0)]), ("5,000 h", [(DRONE, "H_life", 5000.0)])),
    item(G2, "Time per drone drop", "min", f"{DRONE['t_d_min'] * 60:.0f} s",
         ("1 min", [(DRONE, "t_d_min", 1.0)]), ("2 min (base model)", [(DRONE, "t_d_min", 2.0)])),
    item(G2, "Drone turnaround (battery swap, reload)", "min", f"{DRONE['t_turn_min']:g} min",
         ("1 min", [(DRONE, "t_turn_min", 1.0)]), ("5 min", [(DRONE, "t_turn_min", 5.0)])),
    item(G2, "Drones carried per van", "count", "LOW/MID 4 · HIGH 2",
         ("LOW/MID 2 · HIGH 1", ch_dpv(2, 1)), ("LOW/MID 6 · HIGH 2", ch_dpv(6, 2))),
    item(G2, "Van stop time per household", "min", f"{VAN['stop_min']:g} min",
         ("0.5 min", [(VAN, "stop_min", 0.5)]), ("2 min", [(VAN, "stop_min", 2.0)])),
    item(G2, "Van setup time at a launch point", "min", f"{VAN_DRONE['setup_min']:g} min",
         ("1 min", [(VAN_DRONE, "setup_min", 1.0)]), ("5 min", [(VAN_DRONE, "setup_min", 5.0)])),
    item(G2, "Bus roof dock price", "$", f"${BUS_DRONE['dock_price']:,.0f}",
         ("$0", [(BUS_DRONE, "dock_price", 0.0)]), ("$35,000", [(BUS_DRONE, "dock_price", 35000.0)])),
    item(G2, "Roof docks per bus", "count", f"{BUS_DRONE['docks_per_bus']['LOW']}",
         ("2 (base model)", ch_docks(2)), ("8", ch_docks(8))),
    item(G2, "Spare boxes per bus trip", "boxes", f"{BUS['spare_boxes_per_trip']}",
         ("10", [(BUS, "spare_boxes_per_trip", 10)]), ("40", [(BUS, "spare_boxes_per_trip", 40)])),
    item(G3, "Bus driver loads every drone box", "", "dock loads itself (automated)",
         None, (f"{HAND_S:g} s per box at the driver wage", [(EXTRA, "bus_driver_box", True)])),
    item(G3, "Paid attendant all day (each drone bus, each robot station)", "", "none (robot hand-off paid per box)",
         None, ("16 h at the driver / hub worker wage", [(EXTRA, "attendant", True)])),
    item(G3, "Hub worker loads every hub-drone box", "", "not costed (hub costs left out)",
         None, (f"{HAND_S:g} s per box at the hub worker wage", [(EXTRA, "hub_box", True)])),
]
COMBINED = [
    ("Combined", "Drones pessimistic", "price ×2, life 1,000 h, 2-min drops, 1 : 5 supervision",
     ch_drone_price(2.0) + [(DRONE, "H_life", 1000.0), (DRONE, "t_d_min", 2.0)] + ch_ratio(5)),
    ("Combined", "Base model settings (check)", "fee $9.70, 2-min drops, 2 docks, 1 : 5",
     [(BUS, "fee", XB[K_FEE]), (DRONE, "t_d_min", 2.0)] + ch_docks(2) + ch_ratio(5)),
]
# switching-value grids: multiplier (or value) -> changes
GRIDS = [
    ("Drone capital cost per flight hour (price ÷ lifetime)", "× base",
     [0.25, 0.5, 0.75, 1.25, 1.5, 2, 3, 4, 6, 8], ch_drone_price),
    ("Time per drone drop", "min", [0.25, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0], lambda v: [(DRONE, "t_d_min", v)]),
    ("Driver wage", "× base", [0.5, 0.75, 1.25, 1.5, 2.0, 3.0],
     lambda m: [(VAN, "wage_driver", VAN["wage_driver"] * m)]),
    ("Remote operator / supervisor wage", "× base", [0.25, 0.5, 1.5, 2.0, 3.0],
     lambda m: [(REMOTE, "wage", REMOTE["wage"] * m), (DRONE, "wage_op", DRONE["wage_op"] * m)]),
]


def settings():
    """(id, group, item, side, value text, base text, changes) for every run."""
    out = [("base", "Base", f"{SCN_NAME} as run", "base", "", "", [])]
    for i, it in enumerate(ITEMS):
        for side in ("low", "high"):
            if it[side] is not None:
                out.append((f"oat{i:02d}_{side}", it["group"], it["item"], side, it[side][0], it["base"], it[side][1]))
    for j, (g, name, txt, chg) in enumerate(COMBINED):
        out.append((f"comb{j}", g, name, "combined", txt, "", chg))
    for j, (name, unit, vals, fn) in enumerate(GRIDS):
        for v in vals:
            out.append((f"grid{j}_{v:g}", "Switching grid", name, "grid", f"{v:g} {unit}", unit, fn(v)))
    return out


@contextmanager
def applied(changes):
    saved = []
    try:
        for obj, key, val in changes:
            if isinstance(obj, dict):
                saved.append((obj, key, obj[key]))
                obj[key] = val
            else:
                saved.append((obj, key, getattr(obj, key)))
                setattr(obj, key, val)
        yield
    finally:
        for obj, key, old in reversed(saved):
            if isinstance(obj, dict):
                obj[key] = old
            else:
                setattr(obj, key, old)


# ------------------------------------------------------------------ one county, all options
def build_cache(county):
    t0 = time.time()
    h = houses(county)
    D, Tm = vanm.van_matrices(county, h)
    C = dict(county=county, h=h, pool=len(h), D=D, Tm=Tm, pos={i: k + 1 for k, i in enumerate(h.house_id)},
             hids=h.house_id.tolist(), tours={})
    C["P_vd"], C["P_bd"], C["P_br"] = vdm.prepare(county), bdm.prepare(county), brm.prepare(county)
    C["rest"], C["P_rest"] = {}, {}
    for k in DRONES:                       # households hub drones of class k cannot reach (radius rule only)
        _, ph = dhm.evaluate(h, county, k)
        C["rest"][k] = ph[~ph.covered].house_id.tolist()
        C["P_rest"][k] = vdm.prepare(county, keep=C["rest"][k])
    print(f"{county}: cache {time.time() - t0:.0f} s", flush=True)
    return C


def van_row(C, keep=None):
    """Van with driver over all households (keep=None) or a subset, on slices of the full road matrices."""
    key = (None if keep is None else frozenset(keep), VAN["stop_min"], vanm.LOAD, vanm.N_MAX)
    if key not in C["tours"]:
        if keep is None:
            hh = C["h"]
            idx = np.arange(len(hh) + 1)
        else:
            hh = C["h"][C["h"].house_id.isin(set(keep))].reset_index(drop=True)
            idx = np.r_[0, [C["pos"][i] for i in hh.house_id]]
        C["tours"][key] = (hh, vanm.greedy_tours(C["county"], hh, C["D"][np.ix_(idx, idx)], C["Tm"][np.ix_(idx, idx)]))
    hh, tr = C["tours"][key]
    if not len(hh):
        return dict(covered=0, total_cost_day=0.0, cost_per_delivery=np.nan, coverage_pct=0.0, vehicles=0)
    return [r for r in vanm.cost_rows(C["county"], hh, tr) if r["staffing"] == "driver"][0]


def with_extra(r, extra):
    if not extra or not r.get("covered"):
        return r
    r = dict(r)
    tot = r["total_cost_day"] + extra
    r["total_cost_day"] = round(tot, 0)
    r["cost_per_delivery"] = round(tot / r["covered"], 2)
    return r


def evaluate_county(C):
    county, h, pool = C["county"], C["h"], C["pool"]
    rows = []

    def add(option, kind, r):
        rows.append(dict(option=option, kind=kind, covered=int(r.get("covered") or 0),
                         coverage_pct=round(100 * (r.get("covered") or 0) / pool, 1),
                         cost_per_delivery=r.get("cost_per_delivery"), total_cost_day=r.get("total_cost_day"),
                         vehicles=r.get("vehicles")))

    def mix(option, a, b, kind="mix"):
        N = int(a.get("covered") or 0) + int(b.get("covered") or 0)
        tot = (a.get("total_cost_day") or 0) + (b.get("total_cost_day") or 0)
        add(option, kind, dict(covered=N, total_cost_day=round(tot, 0), cost_per_delivery=round(tot / N, 2),
                               vehicles=(a.get("vehicles") or 0) + (b.get("vehicles") or 0)))

    # van alone
    add("Van with driver only", "full", van_row(C))
    # drones from the hub (supervision ratio of the setting)
    lab = ratio_label(REMOTE["veh_per_remote"])
    STAFFING_DRONE.setdefault(lab, REMOTE["veh_per_remote"])
    hub = {}
    for k in DRONES:
        r = [x for x in dhm.evaluate(h, county, k)[0] if x["staffing"] == lab][0]
        if EXTRA["hub_box"]:
            r = with_extra(r, r["covered"] * HAND_S / 3600 * ROBOT["wage_handoff"])
        hub[k] = r
        add(f"Drone from hub · {k}", "chain", r)
    # van + drones, each size (step 15 radius rule)
    for k in DRONES:
        runs = [vdm.evaluate(C["P_vd"], k, rho)[0] for rho in vdm.RHOS]
        top = max(r["coverage_pct"] for r in runs)
        best = min((r for r in runs if r["coverage_pct"] >= top - 0.2), key=lambda r: r["cost_per_delivery"])
        add(f"Van + drones · {k} only", "full", best)
    # bus + drones
    bus = []
    for k in bdm.CLASSES:
        r, ph, _ = bdm.evaluate(C["P_bd"], k)
        extra = 0.0
        if EXTRA["bus_driver_box"]:
            extra += r["covered"] * HAND_S / 3600 * VAN["wage_driver"]
        if EXTRA["attendant"]:
            extra += r["buses"] * COMMON["T_h"] * VAN["wage_driver"]
        r = with_extra(r, extra)
        add(f"Bus + drones · {k}", "chain", r)
        bus.append((f"Bus + drones {k} + Van", r, set(ph[ph.status == "served"].house_id)))
    # bus + robots (step 19 radius rule)
    runs = [brm.evaluate(C["P_br"], rho) for rho in brm.RHOS]
    top = max(r["coverage_pct"] for r, _ in runs)
    ok = [x for x in runs if x[0]["coverage_pct"] >= top - 0.2 and x[0].get("cost_per_delivery") is not None]
    rb, phb = min(ok, key=lambda x: x[0]["cost_per_delivery"]) if ok else runs[0]
    if rb.get("covered") and EXTRA["attendant"]:   # an attendant per station replaces the per-box hand-off pay
        rb = with_extra(rb, rb["stations"] * COMMON["T_h"] * ROBOT["wage_handoff"]
                        - rb["covered"] * ROBOT["handoff_s"] / 3600 * ROBOT["wage_handoff"])
    add("Bus + robots", "chain", rb)
    if phb is not None:
        bus.append(("Bus + robots + Van", rb, set(phb[phb.status == "served"].house_id)))
    # mixes (step 20): hub drones + vans or van + drones LOW for the rest; bus chains + vans for the rest
    for k in DRONES:
        mix(f"Drone from hub {k} + Van", hub[k], van_row(C, C["rest"][k]))
        runs = [vdm.evaluate(C["P_rest"][k], "LOW", rho)[0] for rho in vdm.RHOS]
        top = max(r["covered"] for r in runs)
        w = min((r for r in runs if r["covered"] >= top - 0.002 * pool), key=lambda r: r["cost_per_delivery"])
        mix(f"Drone from hub {k} + Van + drones LOW", hub[k], w)
    for name, r, ids in bus:
        mix(name, r, van_row(C, [i for i in C["hids"] if i not in ids]))
    return rows


def run_county(county, only=None, chunk=(0, 1)):
    C = build_cache(county)
    out = []
    for i, (sid, group, it, side, val, base, chg) in enumerate(settings()):
        if (only and sid not in only) or i % chunk[1] != chunk[0]:
            continue
        t0 = time.time()
        with applied(chg):
            rows = evaluate_county(C)
        for r in rows:
            out.append(dict(setting=sid, group=group, item=it, side=side, value=val, base_value=base, county=county, **r))
        print(f"{county} {sid:14s} {time.time() - t0:5.1f} s", flush=True)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ summary per setting
def exact(opt):
    """Cost per delivery before rounding to the cent (daily total / households served); used for every ranking so
    that two options that round to the same cent are not separated by their names."""
    if "cost_exact" not in opt:
        opt = opt.assign(cost_exact=opt.total_cost_day / opt.covered.where(opt.covered > 0))
    return opt


def summarise(opt):
    opt = exact(opt)
    full = opt[opt.kind.isin(["full", "mix"]) & (opt.coverage_pct >= 99)]
    base_sug = {c: full[(full.setting == "base") & (full.county == c)].sort_values("cost_exact").iloc[0].option
                for c in opt.county.unique()}
    rows = []
    for (sid, c), q in full.groupby(["setting", "county"], sort=False):
        q = q.sort_values(["cost_exact", "option"])
        s, r2 = q.iloc[0], q.iloc[1]
        b = q[q.option == base_sug[c]].iloc[0]
        van = q[q.option == "Van with driver only"].iloc[0]
        a = opt[(opt.setting == sid) & (opt.county == c)].set_index("option")
        bus = a[a.index.str.startswith("Bus") & ~a.index.str.endswith("+ Van") & (a.covered >= 10)]
        bus_best = bus.sort_values("cost_exact").iloc[0] if len(bus) else None
        rows.append(dict(setting=sid, group=s.group, item=s["item"], side=s.side, value=s.value,
                         base_value=s.base_value, county=c, suggested=s.option, suggested_cost=s.cost_per_delivery,
                         changed=s.option != base_sug[c], base_option=base_sug[c],
                         base_option_cost=b.cost_per_delivery, runner_up=r2.option, runner_up_cost=r2.cost_per_delivery,
                         van_cost=van.cost_per_delivery,
                         suggested_cost_exact=round(s.cost_exact, 4), base_option_cost_exact=round(b.cost_exact, 4),
                         runner_up_cost_exact=round(r2.cost_exact, 4),
                         saving_vs_van_pct=round(100 * (1 - s.cost_per_delivery / van.cost_per_delivery), 1),
                         cheapest_bus=None if bus_best is None else bus_best.name,
                         cheapest_bus_cost=np.nan if bus_best is None else bus_best.cost_per_delivery,
                         cheapest_bus_served_pct=np.nan if bus_best is None else bus_best.coverage_pct))
    return pd.DataFrame(rows)


def isdrone(o):
    return "drone" in str(o).lower()


def switching(summ, opt):
    """For each grid and county, moving away from the base value on each side: the first value where another option
    becomes cheaper than the base suggestion, and the first value where no drone option is the cheapest any more.
    Between grid points every option's cost (unrounded) is interpolated linearly, so an option that overtakes between
    two grid points is found even if it is no longer the cheapest at the next grid point."""
    opt = exact(opt)
    full = opt[opt.kind.isin(["full", "mix"]) & (opt.coverage_pct >= 99)]
    base_val = {GRIDS[0][0]: 1.0, GRIDS[1][0]: DRONE["t_d_min"], GRIDS[2][0]: 1.0, GRIDS[3][0]: 1.0}
    T = np.linspace(0, 1, 2001)
    rows = []
    for name, unit, vals, _ in GRIDS:
        for c in COUNTIES:
            b = summ[(summ.setting == "base") & (summ.county == c)]
            if not len(b):
                continue
            b = b.iloc[0]
            g = summ[(summ["item"] == name) & (summ.side == "grid") & (summ.county == c)][["setting", "value"]].copy()
            g["x"] = g.value.str.split().str[0].astype(float)
            g = pd.concat([g, pd.DataFrame([dict(setting="base", value="", x=base_val[name])])])
            C = (full[(full.county == c) & full.setting.isin(g.setting)]
                 .pivot_table(index="option", columns="setting", values="cost_exact"))
            for direction in ("down", "up"):
                side = (g[g.x <= base_val[name]].sort_values("x", ascending=False) if direction == "down"
                        else g[g.x >= base_val[name]].sort_values("x"))
                xs, sids = side.x.to_numpy(), side.setting.tolist()
                sw = dl = None
                for k in range(len(sids) - 1):
                    c0, c1 = C.get(sids[k]), C.get(sids[k + 1])
                    if c0 is None or c1 is None:
                        continue
                    ok = c0.notna() & c1.notna()
                    M = c0[ok].to_numpy()[:, None] + (c1[ok] - c0[ok]).to_numpy()[:, None] * T[None, :]
                    names = c0[ok].index.to_numpy()
                    cheapest = names[M.argmin(axis=0)]
                    if sw is None:
                        # options valid only at the far end can only take over there
                        far = c1[c1.notna() & ~ok]
                        hit = np.flatnonzero(cheapest != b.suggested)
                        if len(hit):
                            t = T[hit[0]]
                            sw = (xs[k] + t * (xs[k + 1] - xs[k]), cheapest[hit[0]])
                        elif len(far) and far.min() < c1.get(b.suggested, np.inf):
                            sw = (xs[k + 1], far.idxmin())
                    if dl is None:
                        dm = np.array([isdrone(o) for o in names])
                        if dm.any() and (~dm).any():
                            gap = M[dm].min(axis=0) - M[~dm].min(axis=0)
                            hit = np.flatnonzero(gap > 0)
                            if len(hit):
                                t = T[hit[0]]
                                nd = M[~dm][:, hit[0]].argmin()
                                dl = (xs[k] + t * (xs[k + 1] - xs[k]), names[~dm][nd])
                    if sw is not None and dl is not None:
                        break
                rows.append(dict(grid=name, unit=unit, county=c, direction=direction, base_option=b.suggested,
                                 holds_through=xs[-1] if sw is None else np.nan,
                                 switch_at=np.nan if sw is None else round(float(sw[0]), 2),
                                 new_option=None if sw is None else sw[1],
                                 drone_limit_at=np.nan if dl is None else round(float(dl[0]), 2),
                                 drone_limit_option=None if dl is None else dl[1]))
    return pd.DataFrame(rows)


def short(o):
    return (o.replace(" only", "").replace("Van with driver", "Van alone").replace("Drone from hub", "Hub drones")
            .replace("Van + drones · ", "Van + drones ").replace(" + Van + drones LOW", " + van-drones LOW"))


def plot(summ, opt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    LOW_C, HIGH_C, FLIP = "#2a78d6", "#eb6834", "#b42318"
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                         "axes.edgecolor": "#b8b6ae", "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 200,
                         "savefig.bbox": "tight"})
    # ---------------- fig20: tornado of the suggested option's cost
    esc = lambda t: str(t).replace("$", r"\$")            # a '$' pair would switch matplotlib to math text
    oat = summ[summ.side.isin(["low", "high"])]
    fig, axes = plt.subplots(1, 3, figsize=(15, 7.6))
    for ax, c in zip(axes, COUNTIES):
        if not (summ.county == c).any():
            ax.set_visible(False)
            continue
        b = summ[(summ.setting == "base") & (summ.county == c)].iloc[0]
        q = oat[oat.county == c]
        items = []
        for it, g in q.groupby("item", sort=False):
            lo, hi = g[g.side == "low"], g[g.side == "high"]
            vlo = lo.base_option_cost.iloc[0] if len(lo) else b.suggested_cost
            vhi = hi.base_option_cost.iloc[0] if len(hi) else b.suggested_cost
            swing = max(abs(vlo - b.suggested_cost), abs(vhi - b.suggested_cost))
            ex = [abs(r_.base_option_cost_exact - b.suggested_cost_exact) for r_ in g.itertuples()]
            flo = bool(lo.changed.iloc[0]) if len(lo) else False
            fhi = bool(hi.changed.iloc[0]) if len(hi) else False
            name = re.sub(r" \(.*?\)", "", it)
            lab = f"{name}\n{esc(' / '.join(g.value))}"
            items.append((swing, lab, (vlo, len(lo) > 0, flo), (vhi, len(hi) > 0, fhi), max(ex)))
        # shown: items that move the cost as displayed (to the cent) or the choice; ordered by the exact swing
        items = [x for x in items if x[0] >= 0.005 or x[2][2] or x[3][2]]
        items.sort(key=lambda x: -x[4])
        items = items[:15]
        span = max([abs(v - b.suggested_cost) for x in items for v in (x[2][0], x[3][0])] + [0.1])
        pad = span * 0.03
        for y, (sw, lab, low, high, _) in enumerate(items):
            for (v, ok, flip), col, dy in ((low, LOW_C, -0.19), (high, HIGH_C, 0.19)):
                if not ok:
                    continue
                d = v - b.suggested_cost
                ax.barh(y + dy, d if abs(d) >= 0.002 else 0.0, left=b.suggested_cost, height=0.36, color=col,
                        edgecolor=FLIP if flip else col, linewidth=1.8 if flip else 0)
                right = d >= 0
                ax.text(v + (pad if right else -pad), y + dy, esc(f"${v:.2f}"), va="center",
                        ha="left" if right else "right", fontsize=6.8, color=FLIP if flip else INK,
                        fontweight="bold" if flip else "normal")
        ax.axvline(b.suggested_cost, color=INK, lw=1)
        ax.set_yticks(range(len(items)), [x[1] for x in items], fontsize=7)
        ax.set_ylim(len(items) - 0.4, -0.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(b.suggested_cost - span * 1.3, b.suggested_cost + span * 1.3)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: esc(f"${x:,.2f}")))
        ax.set_title(esc(f"{c}: {short(b.suggested)} (${b.suggested_cost:.2f})"))
        ax.set_xlabel("Cost per delivery of the suggested option ($)")
    hd = [plt.Rectangle((0, 0), 1, 1, color=LOW_C), plt.Rectangle((0, 0), 1, 1, color=HIGH_C),
          plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=FLIP, linewidth=1.8)]
    fig.legend(hd, ["first value tested", "second value tested",
                    "red outline and value: another option becomes the cheapest at that value (see the table)"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.035), fontsize=8)
    fig.text(0.01, -0.07, esc(f"One item at a time, everything else at {SCN_NAME}. Under each item: first / second value "
             "tested. Every item that moves the suggested option's cost by at least a cent, or which option is the "
             "cheapest, largest effect first (at most 15 per county); the other items are left out."),
             fontsize=7.5, color=INK2)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIG_DIR / "fig20_sensitivity_tornado.png")
    plt.close(fig)

    # ---------------- fig21: switching grids (cost of the base option, van alone, best alternative)
    base_val = {GRIDS[0][0]: 1.0, GRIDS[1][0]: DRONE["t_d_min"], GRIDS[2][0]: 1.0, GRIDS[3][0]: 1.0}
    xl = {GRIDS[0][0]: f"Drone capital cost per flight hour (× {SCN_NAME})", GRIDS[1][0]: "Time per drone drop (min)",
          GRIDS[2][0]: "Driver wage (× cost sheet Base)", GRIDS[3][0]: "Remote supervisor wage (× cost sheet Base)"}
    fig, axes = plt.subplots(3, 4, figsize=(15, 8.4))
    full = exact(opt)
    full = full[full.kind.isin(["full", "mix"]) & (full.coverage_pct >= 99)]
    for j, (name, unit, vals, _) in enumerate(GRIDS):
        for i, c in enumerate(COUNTIES):
            ax = axes[i, j]
            if not (summ.county == c).any():
                ax.set_visible(False)
                continue
            b = summ[(summ.setting == "base") & (summ.county == c)].iloc[0]
            sids = ["base"] + [f"grid{j}_{v:g}" for v in vals]
            xs = [base_val[name]] + list(vals)
            order = np.argsort(xs)
            xs = np.array(xs)[order]
            sids = [sids[k] for k in order]
            def ycost(o):
                return [float(full[(full.setting == s) & (full.county == c) & (full.option == o)].cost_per_delivery.iloc[0])
                        for s in sids]
            alt = []
            for s in sids:
                q = full[(full.setting == s) & (full.county == c) & (full.option != b.suggested)]
                alt.append(q.sort_values("cost_exact").iloc[0])
            ax.plot(xs, ycost(b.suggested), "o-", color=HIGH_C, lw=1.8, ms=4, label=short(b.suggested) + " (suggested)")
            if b.suggested != "Van with driver only":
                ax.plot(xs, ycost("Van with driver only"), "s--", color=INK2, lw=1.2, ms=3.5, label="Van alone")
            ax.plot(xs, [a.cost_per_delivery for a in alt], "^:", color=LOW_C, lw=1.2, ms=3.5,
                    label="cheapest other option")
            prev, ys, labs = None, [], []
            for x, a, s in zip(xs, alt, sids):
                bq = full[(full.setting == s) & (full.county == c) & (full.option == b.suggested)]
                bc, be = float(bq.cost_per_delivery.iloc[0]), float(bq.cost_exact.iloc[0])
                ys += [bc, a.cost_per_delivery]
                if a.cost_exact < be:
                    if a.option != prev:                       # label each new cheapest option once, where it starts
                        labs.append((x, a.cost_per_delivery, short(a.option) + " cheapest"))
                    prev = a.option
                else:
                    prev = None
            if b.suggested != "Van with driver only":
                ys += ycost("Van with driver only")
            lo_, hi_ = min(ys), max(ys)
            if hi_ - lo_ < 0.4:                                 # avoid a zoomed-in axis with repeated tick labels
                mid = (hi_ + lo_) / 2
                ax.set_ylim(mid - 0.25, mid + 0.25)
            (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
            for k, (x, y, t) in enumerate(labs):            # below the point, above it near the bottom, staggered
                low = (y - y0) / (y1 - y0) < 0.2
                dy = 7 if low else (-12 if k % 2 == 0 else -23)
                right = (x - x0) / (x1 - x0) > 0.6
                ax.annotate(t, (x, y), xytext=(-3 if right else 3, dy), textcoords="offset points",
                            ha="right" if right else "left", fontsize=6.5, color=FLIP,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
            ax.axvline(base_val[name], color=GRID, lw=3, zorder=0)
            ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.2f}"))
            if i == 0:
                ax.set_title(name if len(name) < 40 else name.split(" (")[0], fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{c}\ncost per delivery ($)")
            if i == 2:
                ax.set_xlabel(xl[name])
            if i == 0 and j == 0:
                ax.legend(fontsize=6.8, loc="upper left")
            elif j == 0:
                ax.legend(fontsize=6.8, loc="upper left")
    fig.text(0.01, -0.01, f"Grey band: {SCN_NAME} value. Red labels: where another option becomes cheaper than the "
             f"{SCN_NAME} suggestion. Drone capital cost = purchase price ÷ lifetime flight hours (so ×2 = double "
             "price or half the life).", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig21_switching.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--county", choices=COUNTIES)
    ap.add_argument("--plot", action="store_true", help="merge the per-county parts and draw the figures")
    ap.add_argument("--only", nargs="*", help="setting ids to run (default: all)")
    ap.add_argument("--chunk", default="0/1", help="i/n: run every n-th setting starting at i (parallel runs)")
    a = ap.parse_args()
    parts = OUT / "sensitivity_parts"
    parts.mkdir(exist_ok=True)
    ci, cn = (int(x) for x in a.chunk.split("/"))
    if not a.plot:
        for c in ([a.county] if a.county else COUNTIES):
            run_county(c, a.only, (ci, cn)).to_csv(parts / f"{c}_{ci}of{cn}.csv", index=False)
    if a.plot or not a.county:
        order = {s[0]: i for i, s in enumerate(settings())}
        opt = pd.concat([pd.read_csv(f) for f in sorted(parts.glob("*.csv"))])
        opt = opt.assign(_o=opt.setting.map(order), _c=opt.county.map({c: i for i, c in enumerate(COUNTIES)}))
        opt = exact(opt.sort_values(["_o", "_c"], kind="stable").drop(columns=["_o", "_c"]))
        opt.to_csv(OUT / "sensitivity_options.csv", index=False)
        summ = summarise(opt)
        summ.to_csv(OUT / "sensitivity_oat.csv", index=False)
        sw = switching(summ, opt)
        sw.to_csv(OUT / "sensitivity_switching.csv", index=False)
        plot(summ, opt)
        pd.set_option("display.width", 250)
        print(sw.to_string(index=False))
        print(summ[summ.side != "grid"][["county", "item", "value", "suggested", "suggested_cost", "base_option_cost",
                                         "runner_up", "runner_up_cost", "van_cost", "changed"]].to_string(index=False))
