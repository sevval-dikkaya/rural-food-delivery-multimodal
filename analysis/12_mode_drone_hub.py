"""Step 12 - Drone direct from the Parcel Hub (one launch hub per county).

Pool: the 10% occupied-household sample (houses.csv). A household is covered if its drone distance from the hub
(flying around restricted land, step 11) is within the class service radius R = R_spec / 2, i.e. a single-drop
round trip fits the range. Households that can only be reached over restricted land, or that sit inside it, are not
covered (team choice: routes go around it).

Multi-drop flights [D 2026-11-29]: a drone carries floor(payload / 5 lb) boxes (LOW 1, MID 2, HIGH 13) and drops them
one by one before flying back. Greedy flight building: start each flight with the farthest unserved covered household,
then keep adding the nearest unserved household whose leg still lets the drone get back to the hub within R_spec;
stop when the boxes run out or nothing fits. Legs: hub -> first and last -> hub use the drone distance around
restricted land; household -> household legs are straight lines (restricted land not checked on those legs).

Per flight (Representative Drone Models v4, range at full payload kept for the whole flight = conservative):
  L = flight length,  t = L / v + t_d * drops,  E = B * L / R_spec
  Capital = t * Price_drone / LifetimeHours,  Fuel = E * Price_elec,  Carbon = E * g_grid   (per delivery: / drops)
Fleet for one T-hour day (option c): first-fit-decreasing packing of (t + t_turn) per flight into T-hour drones.
Labor = whole remote operators, ceil(drones / n_op), paid the Excel remote-supervision wage for the T-hour shift.
Hub costs (space, loading staff) are common to every hub-based pair and are left out (as in the van baseline).
"""
import math

import numpy as np
import pandas as pd

from modes_common import COMMON, COUNTIES, DRONE, DRONES, OUT, STAFF_DRONE_REP, STAFFING_DRONE, flights, houses, pack, to_xy

T_MIN = COMMON["T_h"] * 60


def evaluate(h, county, k, blocked=None, dist=None):
    """Drone class k flying from the county hub to the households h (any subset of the pool).
    blocked / dist: households that cannot be served and hub -> household flight miles; default = step 11
    (routes around restricted land). Returns (one row per staffing ratio, per-household table)."""
    d = DRONES[k]
    if blocked is None:
        blocked = (h.only_reachable_over_restricted_land | h.in_restricted_land).to_numpy()
    if dist is None:
        dist = h.drone_dist_to_hub_mi.to_numpy()
    xy_all = to_xy(h.lon, h.lat)
    boxes = int(d["w_max"] // COMMON["W_lb"])
    assert boxes >= 1
    cov = (dist <= d["radius"] + 1e-9) & ~blocked
    idx = np.flatnonzero(cov)
    fl = flights(xy_all[idx], dist[idx], boxes, d["R_spec"])
    n = np.array([len(s) for s, _ in fl], int)
    L = np.array([x for _, x in fl], float)
    assert n.sum() == len(idx) and (L <= d["R_spec"] + 1e-6).all()
    t = L / d["v"] * 60 + DRONE["t_d_min"] * n               # minutes per flight
    E = d["B_kwh"] * L / d["R_spec"]                         # kWh per flight
    n_drones = pack(t + DRONE["t_turn_min"], T_MIN) if len(n) else 0
    cap = d["price"] / DRONE["H_life"] * t / 60
    fuel = COMMON["elec_usd_kwh"] * E
    co2 = E * COMMON["g_grid"]
    N = int(n.sum())
    per = (lambda x, r=2: round(x / N, r)) if N else (lambda x, r=2: np.nan)
    rows = []
    for s, n_op in STAFFING_DRONE.items():
        n_ops = 0 if math.isinf(n_op) else math.ceil(n_drones / n_op)   # autonomous: cost floor, no operator
        lab_day = n_ops * DRONE["wage_op"] * COMMON["T_h"]
        tot = cap.sum() + fuel.sum() + lab_day
        rows.append(dict(
            county=county, mode="Drone from hub", variant=k, staffing=s, boxes_per_flight=boxes, pool=len(h),
            covered=N, coverage_pct=round(100 * N / len(h), 1),
            not_covered_range=int(((dist > d["radius"] + 1e-9) & ~blocked).sum()),
            not_covered_restricted=int(blocked.sum()), flights=len(n),
            drops_per_flight=round(N / len(n), 2) if len(n) else 0,
            vehicles=n_drones, operators=n_ops, served_per_vehicle_day=round(N / n_drones, 1) if n_drones else 0,
            mean_flight_mi=round(L.mean(), 2) if len(L) else np.nan, mi_per_delivery=per(L.sum()),
            mean_flight_min=round(t.mean(), 1) if len(t) else np.nan,
            cost_per_delivery=per(tot), cost_capital=per(cap.sum()),
            cost_labor=per(lab_day), cost_fuel=per(fuel.sum(), 3),
            total_cost_day=round(tot, 0), co2_kg_day=round(co2.sum() / 1000, 1),
            g_co2_per_delivery=per(co2.sum(), 0), veh_mi_per_delivery=per(L.sum(), 3),
            veh_min_per_delivery=per(t.sum())))
    fid = np.full(len(h), -1)
    for f, (seq, _) in enumerate(fl):
        fid[idx[seq]] = f
    ph = pd.DataFrame({"house_id": h.house_id, "county": county, "variant": k, "covered": cov, "flight": fid})
    return rows, ph


def fig9(res):
    """Methodology figure (fig9) from the step-12 results."""
    import matplotlib  # noqa: E402
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402
    from modes_common import FIG_DIR  # noqa: E402

    BLUE, AQUA, ORANGE, INK, INK2, GRID = "#2a78d6", "#1baf7a", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                         "axes.edgecolor": "#b8b6ae", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
    col = dict(LOW=BLUE, MID=AQUA, HIGH=ORANGE)
    ks = list(DRONES)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw=dict(width_ratios=[0.8, 1.2, 1.2]))
    ax[0].bar(ks, [DRONES[k]["radius"] for k in ks], color=[col[k] for k in ks], width=0.55)
    for i, k in enumerate(ks):
        d = DRONES[k]
        ax[0].text(i, d["radius"] + 0.2, f"{d['radius']:.1f} mi\n{int(d['w_max'] // COMMON['W_lb'])} box"
                   f"{'es' if d['w_max'] // COMMON['W_lb'] > 1 else ''}/flight", ha="center", fontsize=8)
    ax[0].set(ylabel="Service radius R (mi)", title="Coverage radius", ylim=(0, 13))
    ax[0].grid(axis="x", visible=False)
    w = 0.26
    for j, k in enumerate(ks):
        q = res[(res.variant == k) & (res.staffing == STAFF_DRONE_REP)].set_index("county").loc[COUNTIES]
        x = np.arange(len(COUNTIES)) + (j - 1) * w
        ax[1].bar(x, q.coverage_pct, w * 0.92, color=col[k], label=k)
        ax[2].bar(x, q.cost_per_delivery, w * 0.92, color=col[k], label=k)
        q20 = res[(res.variant == k) & (res.staffing == "1 op : 20 drones")].set_index("county").loc[COUNTIES]
        ax[2].scatter(x, q20.cost_per_delivery, marker="_", s=120, color=INK, zorder=3,
                      label="1 op : 20 drones" if j == 0 else None)
    for a in ax[1:]:
        a.set_xticks(np.arange(len(COUNTIES)), COUNTIES)
        a.grid(axis="x", visible=False)
    ax[1].set(ylabel="Households covered from the hub (%)", title="Coverage (drone from hub)", ylim=(0, 100))
    ax[1].legend(fontsize=7.5, ncol=3, loc="upper left")
    ax[2].set(ylabel="$ per 5 lb delivery", title=f"Cost per delivery (bars {STAFF_DRONE_REP})")
    ax[2].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
    ax[2].yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.0f}"))
    ax[2].legend(fontsize=7.5, ncol=4, loc="upper left")
    ax[2].set_ylim(0, res[res.staffing == STAFF_DRONE_REP].cost_per_delivery.max() * 1.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_representative_drones.png")
    print("saved fig9")


if __name__ == "__main__":
    rows, per_house = [], []
    for county in COUNTIES:
        h = houses(county)
        for k in DRONES:
            r, ph = evaluate(h, county, k)
            rows += r
            per_house.append(ph)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "drone_hub.csv", index=False)
    pd.concat(per_house).to_csv(OUT / "drone_hub_houses.csv", index=False)
    pd.set_option("display.width", 240)
    print(res[res.staffing == STAFF_DRONE_REP].drop(columns=["mode", "staffing", "cost_fuel", "not_covered_restricted",
                                                              "not_covered_range"]).to_string(index=False))
    fig9(res)
