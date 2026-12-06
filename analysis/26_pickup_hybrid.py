"""Step 26 - Delivery + pickup hybrid (run after steps 13, 15 and 16 of a scenario, e.g.
MODES_SCENARIO=base2_s20 python 26_pickup_hybrid.py [--county Crawford] [--plot]).

Idea (presentation feedback, 4 Dec 2026): households that can collect their box at a nearby volunteer-run community
site collect it there; every other household gets home delivery.

Pickup sites and rule: as step 16 (Van + Parcel Hub). Candidate sites = OpenStreetMap places of worship, fire stations,
post offices, libraries, community centres, town halls, social facilities, plus the county's food pantries; sites open
greedily by expected households added (>= 10). A household without a vehicle collects if an open site is within 1 road
mile, a household with a vehicle if one is within 10 road miles.
Vehicle ownership: a household has no vehicle with the zero-vehicle share of its block group (ACS). Step 16 uses this
share as a probability; here every household needs a yes / no to be routed, so ownership is drawn at random with that
chance (N_DRAWS draws with fixed seeds; results are averaged).
Participation: of the households that can collect, a share PHI chooses to (PHI = 100% is the step-16 rule; PHI = 0 is
delivery to everyone); who collects is drawn in each draw too. Within a draw the same random numbers are used for every
PHI, so the curve is smooth.
Pickup side: one or more vans carry the boxes in bulk from the hub to the sites (step 16 bulk_van_days and costs: van
capital, fuel, one driver paid for the whole day); volunteers hand the boxes out (no cost). Paid-site variant: every
site that receives boxes pays one worker for SITE_HOURS at the cost sheet's hub operator wage (with benefits).
Households' own trips are not costed (group decision); their miles are reported.
Delivery side: the households that do not collect get home delivery, on exactly those households, by the van alone
(step 13 tours) or van + drones (step 15, each size, radius rule); the cheaper combined option is used.
Shared fleet: every delivery van day and every supply day starts and ends at the hub, so a supply day first goes into
the spare time of a delivery van (first fit decreasing within the T-hour day; one driver paid for the whole day per
van, as everywhere else); only supply days that do not fit add vans. With no pickups this is exactly the delivery
option alone. (Separate fleets, as in the step-20 mixes, are also reported.)
Cost per household = (vans, fuel and drivers of both sides + drones) / households served.

Writes results/modes_<scenario>/pickup_hybrid_draws.csv, pickup_hybrid.csv, pickup_sites_used.csv and
figures/<scenario>/fig22_pickup_hybrid.png.
"""
import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

import modes_common as mc
from modes_common import (COMMON, COUNTIES, DRONES, FIG_DIR, OUT, PICKUP, ROBOT, VAN, greedy_sites, hub, houses,
                          pickup_sites, road_miles, to_xy)

HERE = Path(__file__).resolve().parent
PHIS = (0.0, 0.25, 0.5, 0.75, 1.0)
N_DRAWS = 5
SITE_HOURS = 4.0              # [A] paid-site variant: one worker per site for a 4-hour pickup window
SITE_WAGE = ROBOT["wage_handoff"]     # cost sheet 'Parcel hub (staffed)' operator wage x benefits


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


vanm, vdm, vhm = load("13_mode_van"), load("15_mode_van_drones"), load("16_mode_van_hub")
_NETS = {}


def cached_net(county):
    if county not in _NETS:
        _NETS[county] = mc.RoadNet(county)
    return _NETS[county]


for _m in (vanm, vdm):
    _m.RoadNet = cached_net
DAY_COST = VAN["wage_driver"] * COMMON["T_h"]          # one driver paid for the whole day
T_H = COMMON["T_h"]

# keep the van days of every van + drones evaluation (to share vans with the site supply loops)
_orig_van_days, _LAST_DAYS = vdm.van_days, []


def _van_days(*a, **k):
    d = _orig_van_days(*a, **k)
    _LAST_DAYS.append(d)
    return d


vdm.van_days = _van_days


def supply(Tm, Dm, demand):
    """Step 16 bulk supply of the open sites: (cost without drivers, hours of each van day, van miles)."""
    demand = {s: b for s, b in demand.items() if b > 0}
    if not demand:
        return 0.0, [], 0.0
    days = vhm.bulk_van_days(Tm, Dm, demand)
    cap = (days.t_h * VAN["price"] / VAN["engine_h"] + days.d_mi * VAN["maint_usd_mi"]).sum()
    fuel = (days.d_mi * VAN["fuel_usd_gal"] / VAN["mpg"]).sum()
    return float(cap + fuel), days.t_h.tolist(), float(days.d_mi.sum())


def shared_vans(deliv_hours, supply_hours):
    """Vans needed when the supply days go first into the spare time of the delivery vans (first fit decreasing);
    each delivery van day and supply day starts and ends at the hub, so one van and driver can do both."""
    bins = list(deliv_hours)
    for x in sorted(supply_hours, reverse=True):
        for i, b in enumerate(bins):
            if b + x <= T_H + 1e-9:
                bins[i] += x
                break
        else:
            bins.append(x)
    return len(bins)


def delivery(C, ids):
    """Home-delivery options (van alone, van + drones of each size) on exactly the households ids:
    list of dict(option, covered, nonlabor = cost without drivers, hours = van-day lengths)."""
    if not ids:
        return [dict(option="none", covered=0, nonlabor=0.0, hours=[])]
    h = C["h"]
    hh = h[h.house_id.isin(set(ids))].reset_index(drop=True)
    idx = np.r_[0, [C["pos"][i] for i in hh.house_id]]
    tr = vanm.greedy_tours(C["county"], hh, C["D"][np.ix_(idx, idx)], C["Tm"][np.ix_(idx, idx)])
    v = [r for r in vanm.cost_rows(C["county"], hh, tr) if r["staffing"] == "driver"][0]
    opts = [dict(option="Van", covered=int(v["covered"]), nonlabor=float(v["total_cost_day"]) - len(tr) * DAY_COST,
                 hours=tr.t_h.tolist())]
    P = vdm.prepare(C["county"], keep=list(ids))
    for k in DRONES:
        runs = []
        for rho in vdm.RHOS:
            try:
                _LAST_DAYS.clear()
                r = vdm.evaluate(P, k, rho)[0]
                runs.append((r, _LAST_DAYS[-1].t_h.tolist()))
            except (AssertionError, ValueError):
                pass
        if runs:
            top = max(r["covered"] for r, _ in runs)
            w, hrs = min(((r, x) for r, x in runs if r["covered"] >= top - 0.002 * len(ids)),
                         key=lambda z: z[0]["cost_per_delivery"])
            opts.append(dict(option=f"Van + drones {k}", covered=int(w["covered"]),
                             nonlabor=float(w["total_cost_day"]) - w["vehicles"] * DAY_COST, hours=hrs))
    # options that serve (almost) all of these households, as for the suggested approach
    return [o for o in opts if o["covered"] >= 0.99 * len(ids)] or opts


def run_county(county):
    t0 = time.time()
    h = houses(county)
    n = len(h)
    p = h.bg_share_no_vehicle.fillna(h.bg_share_no_vehicle.mean()).to_numpy()
    D, Tm = vanm.van_matrices(county, h)
    C = dict(county=county, h=h, D=D, Tm=Tm, pos={i: k + 1 for k, i in enumerate(h.house_id)})
    # pickup sites (step 16)
    net = cached_net(county)
    hxy = to_xy(h.lon, h.lat)
    sites = pickup_sites(county)
    sxy = to_xy(sites.lon, sites.lat)
    Dsh = road_miles(net, sxy, hxy)
    chosen = greedy_sites(Dsh, p)
    Dc = Dsh[chosen]
    m = Dc.min(axis=0)
    near = np.argmin(Dc, axis=0)
    walk, drive = m <= PICKUP["walk_mi"], m <= PICKUP["drive_mi"]
    q = p * walk + (1 - p) * drive                                       # step 16 expected pickup
    hb = hub(county)
    node, emi, emin = net.snap(np.vstack([to_xy([hb.lon], [hb.lat]), sxy[chosen]]))
    un, inv = np.unique(node, return_inverse=True)
    Dn, Tn = net.matrices(un)
    Dm = Dn[np.ix_(inv, inv)] + emi[:, None] + emi[None, :]
    Tsm = Tn[np.ix_(inv, inv)] + emin[:, None] + emin[None, :]
    np.fill_diagonal(Dm, 0)
    np.fill_diagonal(Tsm, 0)
    used = sites.iloc[chosen].assign(county=county,
                                     households_within_1mi=[int(((near == i) & walk).sum()) for i in range(len(chosen))],
                                     households_nearest=[int((near == i).sum()) for i in range(len(chosen))])
    print(f"{county}: {len(chosen)} sites, expected pickups {q.sum():.0f} ({100 * q.mean():.1f}%), "
          f"{time.time() - t0:.0f} s", flush=True)
    rows, cache = [], {}
    for s in range(N_DRAWS):
        rng = np.random.default_rng(1000 + s)
        noveh = rng.random(n) < p
        U = rng.random(n)
        eligible = walk | (~noveh & drive)
        for phi in PHIS:
            pick = eligible & (U < phi)
            demand = pd.Series(near[pick] + 1).value_counts().to_dict()
            sup, sup_hours, sup_mi = supply(Tsm, Dm, demand)
            n_sites = len(demand)
            ids = h.house_id[~pick].tolist()
            key = frozenset(ids)
            if key not in cache:
                cache[key] = delivery(C, ids)
            # shared fleet: the supply days fill spare time in the delivery vans first; cheapest delivery option
            best = None
            for o in cache[key]:
                vans = shared_vans(o["hours"], sup_hours)
                tot = sup + o["nonlabor"] + vans * DAY_COST
                served = int(pick.sum()) + o["covered"]
                if best is None or tot / served < best[0] / best[1]:
                    best = (tot, served, o, vans)
            tot, served, dv, vans = best
            sep_vans = len(dv["hours"]) + len(sup_hours)
            staff = n_sites * SITE_HOURS * SITE_WAGE
            veh_pick = pick & ~noveh
            rows.append(dict(
                county=county, phi=phi, draw=s, pool=n, sites_open=len(chosen), sites_used=n_sites,
                eligible=int(eligible.sum()), pickups=int(pick.sum()), pickup_pct=round(100 * pick.mean(), 1),
                delivered=int(dv["covered"]), not_served=n - served, served_pct=round(100 * served / n, 1),
                delivery_option=dv["option"], delivery_vans=len(dv["hours"]), supply_van_days=len(sup_hours),
                vans_shared=vans, vans_saved_by_sharing=sep_vans - vans, total_cost_day=round(tot, 0),
                site_staff_cost_day=round(staff, 0), cost_per_household=round(tot / served, 2),
                cost_per_household_paid_sites=round((tot + staff) / served, 2),
                cost_per_household_separate_fleets=round((tot + (sep_vans - vans) * DAY_COST) / served, 2),
                no_vehicle_households=int(noveh.sum()), no_vehicle_pickups=int((pick & noveh).sum()),
                no_vehicle_delivered=int((~pick & noveh).sum()),
                household_mi_one_way=round(float(m[pick].mean()), 2) if pick.any() else np.nan,
                household_vehicle_mi_round_trip_day=round(float(2 * m[veh_pick].sum()), 0),
                supply_van_mi=round(sup_mi, 0)))
            print(f"{county} draw {s} phi {phi:.2f}: {rows[-1]['pickup_pct']}% pick up, "
                  f"${rows[-1]['cost_per_household']:.2f} ({dv['option']}, {vans} vans), {time.time() - t0:.0f} s",
                  flush=True)
    return pd.DataFrame(rows), used, dict(county=county, expected_pickups=round(float(q.sum()), 0),
                                          expected_pickup_pct=round(100 * q.mean(), 1))


def plot(summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                         "axes.edgecolor": "#b8b6ae", "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 200,
                         "savefig.bbox": "tight"})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, c in zip(axes, COUNTIES):
        q = summ[summ.county == c].sort_values("phi")
        if not len(q):
            continue
        ax.plot(q.pickup_pct, q.cost_per_household, "o-", color="#2a78d6", lw=2, ms=6,
                label="Volunteer-run sites (base)")
        ax.plot(q.pickup_pct, q.cost_per_household_paid_sites, "s--", color="#eb6834", lw=1.6, ms=5,
                label=f"Paid worker at each site ({SITE_HOURS:g} h)")
        for _, r in q.iterrows():
            ax.annotate(f"${r.cost_per_household:.2f}", (r.pickup_pct, r.cost_per_household), xytext=(0, -13),
                        textcoords="offset points", ha="center", fontsize=7.5, color=INK)
        r0 = q.iloc[0]
        ax.text(0.02, 0.04, f"0% = everyone gets home delivery ({r0.delivery_option.replace('Van + drones', 'van + drones')})",
                transform=ax.transAxes, fontsize=7.5, color=INK2)
        ax.set(title=c, xlabel="Households collecting at a pickup site (%)", xlim=(-4, 104),
               ylim=(0, max(q.cost_per_household_paid_sites.max(), q.cost_per_household.max()) * 1.25))
        ax.set_ylabel("Cost per household served ($)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.2f}"))
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.text(0.02, -0.03, "Each point: mean of 5 random draws of vehicle ownership and of which eligible households collect. "
             "Households that do not collect get home delivery (the cheaper of van alone and van + drones on exactly those "
             "households). Households' own trips are not costed.", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig22_pickup_hybrid.png")
    plt.close(fig)
    pickup_map()


def pickup_map():
    """fig23: open pickup sites (step 16) and who can reach them: within 1 road mile (anyone can collect), 1-10 mi
    (households with a vehicle), farther (home delivery)."""
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from modes_common import CRS_M, GIS
    hh = pd.read_csv(OUT / "van_hub_houses.csv")
    st = pd.read_csv(OUT / "van_hub_sites.csv")
    G = {k: gpd.read_file(GIS / "three_counties.gpkg", layer=k).to_crs(CRS_M) for k in ("counties", "lands")}
    C1, C2, C3, LAND = "#2a78d6", "#a9c8f0", "#eb6834", "#dbe8d4"
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    for ax, c in zip(axes, COUNTIES):
        h = houses(c).merge(hh[hh.county == c][["house_id", "road_mi_to_site"]], on="house_id", how="left")
        xy = to_xy(h.lon, h.lat)
        cty = G["counties"][G["counties"].NAME.str.startswith(c)]
        land = G["lands"][(G["lands"].county == c) & (G["lands"].status == "restricted")]
        if len(land):
            land.plot(ax=ax, color=LAND, lw=0)
        cty.boundary.plot(ax=ax, color="#444", lw=0.6)
        m = h.road_mi_to_site.to_numpy()
        s = 1.4 if len(h) > 1000 else 7
        for cond, col, z in (((m > PICKUP["walk_mi"]) & (m <= PICKUP["drive_mi"]), C2, 1), (m <= PICKUP["walk_mi"], C1, 2),
                             (m > PICKUP["drive_mi"], C3, 3)):
            ax.scatter(xy[cond, 0], xy[cond, 1], s=s, color=col, lw=0, zorder=z)
        q = st[st.county == c]
        sxy = to_xy(q.lon, q.lat)
        ax.scatter(sxy[:, 0], sxy[:, 1], marker="^", s=46, color="#111", edgecolor="white", lw=0.6, zorder=7)   # sites above the hub star
        hb = hub(c)
        hxy = to_xy([hb.lon], [hb.lat])
        ax.scatter(hxy[:, 0], hxy[:, 1], marker="*", s=110, color="#d9480f", edgecolor="white", lw=0.6, zorder=6)
        x0, y0, x1, y1 = cty.total_bounds
        ax.set_xlim(x0 - 1500, x1 + 1500)
        ax.set_ylim(y0 - 1500, y1 + 1500)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(f"{c}: {len(q)} pickup sites", loc="left", fontsize=10, fontweight="bold")
        ax.text(0.01, 0.0, f"within 1 mi {100 * (m <= 1).mean():.0f}% · 1–10 mi {100 * ((m > 1) & (m <= 10)).mean():.0f}% · "
                f"farther {100 * (m > 10).mean():.1f}%", transform=ax.transAxes, fontsize=7.5)
    hd = [Line2D([], [], marker="o", ls="", color=C1, label="within 1 road mile of a site (anyone can collect)"),
          Line2D([], [], marker="o", ls="", color=C2, label="1–10 road miles (households with a vehicle can collect)"),
          Line2D([], [], marker="o", ls="", color=C3, label="farther than 10 miles (home delivery)"),
          Line2D([], [], marker="^", ls="", color="#111", label="open pickup site (church, fire station, library, ...)"),
          Line2D([], [], marker="*", ls="", color="#d9480f", markersize=10, label="hub"),
          Patch(color=LAND, label="restricted land")]
    fig.legend(handles=hd, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig23_pickup_sites_map.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--county", choices=COUNTIES)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    parts = OUT / "pickup_parts"
    parts.mkdir(exist_ok=True)
    if not a.plot:
        for c in ([a.county] if a.county else COUNTIES):
            d, used, ex = run_county(c)
            d.to_csv(parts / f"{c}_draws.csv", index=False)
            used.to_csv(parts / f"{c}_sites.csv", index=False)
            pd.DataFrame([ex]).to_csv(parts / f"{c}_expected.csv", index=False)
    if a.plot or not a.county:
        cs = [c for c in COUNTIES if (parts / f"{c}_draws.csv").exists()]
        d = pd.concat([pd.read_csv(parts / f"{c}_draws.csv") for c in cs])
        d.to_csv(OUT / "pickup_hybrid_draws.csv", index=False)
        pd.concat([pd.read_csv(parts / f"{c}_sites.csv") for c in cs]).to_csv(OUT / "pickup_sites_used.csv", index=False)
        ex = pd.concat([pd.read_csv(parts / f"{c}_expected.csv") for c in cs])
        num = [c for c in d.columns if c not in ("county", "phi", "draw", "delivery_option")]
        g = d.groupby(["county", "phi"], sort=False)
        summ = g[num].mean().round(2).reset_index()
        summ["cost_min"] = g.cost_per_household.min().values
        summ["cost_max"] = g.cost_per_household.max().values
        summ["delivery_option"] = g.delivery_option.agg(lambda s: s.value_counts().index[0]).values
        summ = summ.merge(ex, on="county")
        summ.to_csv(OUT / "pickup_hybrid.csv", index=False)
        plot(summ)
        pd.set_option("display.width", 250)
        print(summ[["county", "phi", "pickup_pct", "served_pct", "delivered", "delivery_option", "vans_shared",
                    "total_cost_day", "cost_per_household", "cost_min", "cost_max", "cost_per_household_paid_sites",
                    "cost_per_household_separate_fleets", "household_mi_one_way"]].to_string(index=False))
