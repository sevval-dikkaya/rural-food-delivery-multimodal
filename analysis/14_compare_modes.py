"""Step 14 - Comparison of all modal pairs per county (run after steps 12, 13, 15-20).

Writes results/modes/comparison.csv (one row per county x mode x variant x staffing), results/modes/summary.csv
(the representative variant of each mode), results/modes/break_even.csv, results/modes/fee_revenue.csv and the
figures fig11 (cost and coverage), fig12 (coverage and capacity), fig13 (cost breakdown), fig14 (miles, time, CO2),
fig15 (sensitivity). Representative variants: van with driver; drones with 1 remote operator : 5 drones;
van + drones with the driver launching the drones; bus modes as simulated on the weekday timetable.
Self-pickup chains (Van + Parcel Hub, Bus + Parcel Hub; steps 16 and 18) are left out of the comparison
(group decision, 29 Nov 2026).
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modes_common import BUS, BUS_DRONE, COMMON, COUNTIES, DRONE, DRONES, FIG_DIR, OUT, REMOTE, ROOT, STAFF_DRONE_REP, STAFF_POD_REP, SUP, houses

FIG = FIG_DIR
DAYS_PER_YEAR = 12                     # [A] one monthly food box per household
R = lambda f: pd.read_csv(OUT / f)
W0, W1 = (x // 60 for x in BUS["window"])
DAY_TXT = f"one {COMMON['T_h']:g}-hour day ({W0:02d}:00–{W1:02d}:00)"

van, dh, vd = R("van.csv"), R("drone_hub.csv"), R("van_drones.csv")
bd, br, mix = R("bus_drones.csv"), R("bus_robots.csv"), R("mixed.csv")

# ------------------------------------------------------------------ zero-vehicle households reached
pnv = pd.concat([houses(c)[["house_id", "county", "bg_share_no_vehicle"]] for c in COUNTIES])
pnv["p"] = pnv.bg_share_no_vehicle.fillna(pnv.bg_share_no_vehicle.mean())


def zero_veh(county, served_ids):
    q = pnv[pnv.county == county]
    return round(100 * q.p[q.house_id.isin(set(served_ids))].sum() / q.p.sum(), 1)


dhh, vdh = R("drone_hub_houses.csv"), R("van_drones_houses.csv")
bdh, brh = R("bus_drones_houses.csv"), R("bus_robots_houses.csv")
for df, src, col, ok in ((dh, dhh, "covered", True), (vd, vdh, "covered", True)):
    df["zero_vehicle_reach_pct"] = [zero_veh(r.county, src[(src.county == r.county) & (src.variant == r.variant)
                                                          & (src[col] == ok)].house_id) for r in df.itertuples()]
bd["zero_vehicle_reach_pct"] = [zero_veh(r.county, bdh[(bdh.county == r.county) & (bdh.variant == r.variant)
                                                       & (bdh.status == "served")].house_id) for r in bd.itertuples()]
br["zero_vehicle_reach_pct"] = [zero_veh(r.county, brh[(brh.county == r.county) & (brh.status == "served")].house_id)
                                if r.covered else 0.0 for r in br.itertuples()]
van["zero_vehicle_reach_pct"] = 100.0

# ------------------------------------------------------------------ one long table
van = van.assign(variant="Van", drones=0)
dh = dh.assign(drones=dh.vehicles)
bd = bd.assign(drones=bd.vehicles)
br = br.assign(drones=0)
COLS = ["county", "mode", "variant", "staffing", "pool", "covered", "coverage_pct", "reachable_pct", "vehicles",
        "drones", "operators", "served_per_vehicle_day", "cost_per_delivery", "total_cost_day", "veh_mi_per_delivery",
        "veh_min_per_delivery", "g_co2_per_delivery", "co2_kg_day", "zero_vehicle_reach_pct", "fee_revenue_day"]
allm = pd.concat([d.reindex(columns=COLS) for d in (van, dh, vd, bd, br)], ignore_index=True)
allm.to_csv(OUT / "comparison.csv", index=False)

REP = [("Van (baseline)", "Van", "driver", "Van with driver"),
       ("Drone from hub", "LOW", STAFF_DRONE_REP, "Drone from hub · LOW"),
       ("Drone from hub", "MID", STAFF_DRONE_REP, "Drone from hub · MID"),
       ("Drone from hub", "HIGH", STAFF_DRONE_REP, "Drone from hub · HIGH"),
       ("Van + drones", "LOW", "driver", "Van + drones · LOW"),
       ("Van + drones", "MID", "driver", "Van + drones · MID"),
       ("Van + drones", "HIGH", "driver", "Van + drones · HIGH"),
       ("Bus + drones", "LOW", STAFF_DRONE_REP, "Bus + drones · LOW"),
       ("Bus + drones", "MID", STAFF_DRONE_REP, "Bus + drones · MID"),
       ("Bus + robots", "Pod", STAFF_POD_REP, "Bus + robots")]
GROUP = {"Van (baseline)": 0, "Drone from hub": 1, "Van + drones": 2, "Bus + drones": 4, "Bus + robots": 4}
rows = []
for c in COUNTIES:
    for mode, var, st, label in REP:
        r = allm[(allm.county == c) & (allm["mode"] == mode) & (allm.variant == var) & (allm.staffing == st)]
        rows.append(dict(r.iloc[0].to_dict(), label=label) if len(r) else dict(county=c, mode=mode, variant=var,
                                                                               label=label))
    m = mix[(mix.county == c) & mix.suggested].iloc[0]          # cheapest mix
    rows.append(dict(county=c, mode="Mixed", variant=m.drone_class, label=f"Mix: {m.mix}",
                     pool=m.pool, covered=m.covered, coverage_pct=m.coverage_pct, cost_per_delivery=m.cost_per_delivery,
                     total_cost_day=m.total_cost_day, g_co2_per_delivery=m.g_co2_per_delivery))
summ = pd.DataFrame(rows)
# display share: floored from the counts so that a chain that misses any household never shows 100%
summ["cov_disp"] = np.floor(1000 * summ.covered / summ.pool) / 10
summ.to_csv(OUT / "summary.csv", index=False)

# suggested approach: the cheapest option that serves (almost) every household: single chains or mixes
opts = []
for c in COUNTIES:
    for _, r in summ[(summ.county == c) & (summ["mode"].isin(["Van (baseline)", "Van + drones"]))].iterrows():
        opts.append(dict(county=c, option=r.label + " only", coverage_pct=r.coverage_pct, cov_disp=r.cov_disp,
                         cost_per_delivery=r.cost_per_delivery, total_cost_day=r.total_cost_day,
                         g_co2_per_delivery=r.g_co2_per_delivery))
    for _, r in mix[mix.county == c].iterrows():
        opts.append(dict(county=c, option=r.mix, coverage_pct=r.coverage_pct,
                         cov_disp=math.floor(1000 * r.covered / r.pool) / 10, cost_per_delivery=r.cost_per_delivery,
                         total_cost_day=r.total_cost_day, g_co2_per_delivery=r.g_co2_per_delivery))
opts = pd.DataFrame(opts)
full = opts.coverage_pct >= 99
opts["suggested"] = False
for c in COUNTIES:
    q = opts[(opts.county == c) & full]
    opts.loc[q.cost_per_delivery.idxmin(), "suggested"] = True
opts.to_csv(OUT / "suggested.csv", index=False)

# ------------------------------------------------------------------ break-even and fee revenue
vcost = {c: float(van[(van.county == c) & (van.staffing == "driver")].cost_per_delivery.iloc[0]) for c in COUNTIES}
be = []
for df in (bd, br):
    for r in df.itertuples():
        if not r.covered or pd.isna(r.cost_per_delivery):
            continue
        # one box per household served, so the fee per box adds exactly the fee to the cost per delivery
        # (uses the per-delivery cost, not total_cost_day, which steps 17 and 19 round to whole dollars)
        nonfee = r.cost_per_delivery - BUS["fee"]
        be.append(dict(county=r.county, mode=r.mode, variant=r.variant, cost_per_delivery=r.cost_per_delivery,
                       van_cost=vcost[r.county], cost_without_fee=round(nonfee, 2),
                       break_even_fee=round(vcost[r.county] - nonfee, 2)))
for r in dh[dh.staffing == STAFF_DRONE_REP].itertuples():
    lab5 = math.ceil(r.vehicles / SUP) * REMOTE["wage"] * COMMON["T_h"]
    other = r.total_cost_day - lab5
    need = None                                     # None = never: even one operator for all drones costs more
    for n_op in range(1, int(r.vehicles) + 1):
        if (other + math.ceil(r.vehicles / n_op) * REMOTE["wage"] * COMMON["T_h"]) / r.covered <= vcost[r.county]:
            need = n_op
            break
    # why 'never': drone capital and energy alone above the van, or one operator for the whole day too costly
    reason = None if need is not None else ("capital" if other / r.covered > vcost[r.county] else "operator")
    be.append(dict(county=r.county, mode=r.mode, variant=r.variant, cost_per_delivery=r.cost_per_delivery,
                   van_cost=vcost[r.county], break_even_drones_per_operator=need,
                   never=need is None, never_reason=reason))
be = pd.DataFrame(be)
be.to_csv(OUT / "break_even.csv", index=False)
fee = []
for df in (bd, br):
    for r in df.itertuples():
        served = r.covered
        reach = r.reachable                                       # households that could get a box
        days = math.ceil(reach / served) if served else None
        fee.append(dict(county=r.county, mode=r.mode, variant=r.variant, boxes_per_day=int(served),
                        fee_per_day=round(BUS["fee"] * served, 0),
                        fee_per_year_one_day_a_month=round(BUS["fee"] * served * DAYS_PER_YEAR, 0),
                        reachable_households=int(round(reach)), delivery_days_per_month_for_all=days,
                        fee_per_year_all_reachable=round(BUS["fee"] * reach * DAYS_PER_YEAR, 0) if served else np.nan))
pd.DataFrame(fee).to_csv(OUT / "fee_revenue.csv", index=False)

# ------------------------------------------------------------------ figures
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL = {"Van": "#52514e", "LOW": "#2a78d6", "MID": "#1baf7a", "HIGH": "#eb6834", "Bus": "#8b5cf6", "Pod": "#b0743c"}
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "axes.edgecolor": "#b8b6ae", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def ypos(labels_modes):
    y, out, last = 0.0, [], None
    for m in labels_modes:
        if last is not None and GROUP.get(m, 5) != GROUP.get(last, 5):
            y += 0.5
        out.append(y)
        y += 1
        last = m
    return out


def colour(r):
    return "#c9a227" if r["mode"] == "Mixed" else COL.get(r["variant"], "#888")


def pct(x):
    return f"{math.floor(x * 10) / 10:g}%"


# fig11: cost per delivery with coverage label (chains above XMAX are drawn to the edge and labelled with their cost)
XMAX = 25
q0 = summ[summ.county == COUNTIES[0]]
Y = ypos(list(q0["mode"]))
fig, axes = plt.subplots(1, 3, figsize=(13, 6.2), sharey=True)
for ax, c in zip(axes, COUNTIES):
    q = summ[summ.county == c].reset_index(drop=True)
    xmax = XMAX
    for y, (_, r) in zip(Y, q.iterrows()):
        if pd.isna(r.cost_per_delivery) or not r.get("covered"):
            ax.text(0.1, y, "no household served", va="center", fontsize=7.5, color=INK2, style="italic")
            continue
        v = min(r.cost_per_delivery, xmax / 1.05)
        ax.barh(y, v, height=0.72, color=colour(r))
        extra = ""
        if r["mode"] == "Mixed":
            extra = "  (" + r.label.replace("Mix: Drone from hub ", "hub drones ") + ")"
        if r.cost_per_delivery > xmax / 1.05:                      # off scale: label inside the bar
            ax.text(v - xmax * 0.012, y, f"${r.cost_per_delivery:.2f} · {pct(r.cov_disp)} (off scale)", va="center",
                    ha="right", fontsize=7.5, color="white", fontweight="bold")
        else:
            ax.text(v + xmax * 0.012, y, f"${r.cost_per_delivery:.2f} · {pct(r.cov_disp)}{extra}", va="center",
                    fontsize=7.5, color=INK)
    ax.set(title=f"{c} ({int(q.pool.dropna().iloc[0]):,} households)", xlim=(0, xmax),
           xlabel="Cost per 5 lb delivery ($)")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.0f}"))
axes[0].set_yticks(Y, ["Cheapest mix" if m == "Mixed" else lab for m, lab in zip(q0["mode"], q0.label)])
axes[0].invert_yaxis()
fig.text(0.02, -0.02, f"Label: cost per delivery · households served in {DAY_TXT}. Drones: 1 remote operator : {SUP}; "
         "van + drones: the driver launches the drones; bus modes: weekday timetable, "
         f"{BUS['spare_boxes_per_trip']} spare boxes per trip.",
         fontsize=7.5, color=INK2)
fig.tight_layout()
fig.savefig(FIG / "fig11_modes_comparison.png")
plt.close(fig)

# fig12: coverage (served vs reachable) and households per vehicle-day
fig, axes = plt.subplots(1, 3, figsize=(13, 6.2), sharey=True)
for ax, c in zip(axes, COUNTIES):
    q = summ[summ.county == c].reset_index(drop=True)
    for y, (_, r) in zip(Y, q.iterrows()):
        reach = r.get("reachable_pct")
        if pd.notna(reach) and reach > (r.coverage_pct or 0):
            ax.barh(y, reach, height=0.72, color=colour(r), alpha=0.25)
        ax.barh(y, r.coverage_pct if pd.notna(r.coverage_pct) else 0, height=0.72, color=colour(r))
        txt = pct(r.cov_disp if pd.notna(r.cov_disp) else 0)
        if pd.notna(reach) and reach > (r.coverage_pct or 0):
            txt += f" (reach {pct(reach)})"
        ax.text(min(max(reach if pd.notna(reach) else 0, r.coverage_pct or 0), 100) + 1.5, y, txt, va="center",
                fontsize=7.5)
    ax.set(title=c, xlim=(0, 140), xlabel="Households served in one day (%)")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(Y, ["Cheapest mix" if m == "Mixed" else lab for m, lab in zip(q0["mode"], q0.label)])
axes[0].invert_yaxis()
fig.text(0.02, -0.02, f"Dark: served in {DAY_TXT}. Light: within reach of the mode but not served that day "
         "(limited by bus trips, docks, spare space, or stops where a drone can rejoin its bus).", fontsize=7.5,
         color=INK2)
fig.tight_layout()
fig.savefig(FIG / "fig12_coverage.png")
plt.close(fig)

# fig13: cost breakdown per delivery (vehicles / staff / transit fee)
def parts(r):
    m, d = r["mode"], r
    if m == "Van (baseline)":
        return d.get("cost_capital", 0) + d.get("cost_fuel", 0), d.get("cost_labor", 0), 0
    if m == "Drone from hub":
        return d.get("cost_capital", 0) + d.get("cost_fuel", 0), d.get("cost_labor", 0), 0
    if m == "Van + drones":
        return d.get("cost_van", 0) + d.get("cost_drone", 0), d.get("cost_labor", 0), 0
    if m == "Bus + drones":
        return d.get("cost_drone", 0), d.get("cost_labor", 0), d.get("cost_fee", 0)
    if m == "Bus + robots":
        return d.get("cost_robot", 0), d.get("cost_labor", 0), d.get("cost_fee", 0)
    return np.nan, np.nan, np.nan


SRC = {"Van (baseline)": van, "Drone from hub": dh, "Van + drones": vd, "Bus + drones": bd, "Bus + robots": br}
brk = []
for c in COUNTIES:
    for mode, var, st, label in REP:
        df = SRC[mode]
        r = df[(df.county == c) & (df["mode"] == mode) & (df.variant == var) & (df.staffing == st)]
        if not len(r) or not r.iloc[0].get("covered"):
            continue
        a, b_, f = parts(r.iloc[0].to_dict())
        brk.append(dict(county=c, label=label, vehicles=a, staff=b_, fee=f, total=r.iloc[0].cost_per_delivery))
brk = pd.DataFrame(brk).fillna(0)
brk.to_csv(OUT / "cost_breakdown.csv", index=False)
fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
labels = [x[3] for x in REP]
yy = ypos([x[0] for x in REP])
for ax, c in zip(axes, COUNTIES):
    q = brk[brk.county == c].set_index("label")
    for y, lab in zip(yy, labels):
        if lab not in q.index:
            ax.text(0.1, y, "no household served", va="center", fontsize=7.5, color=INK2, style="italic")
            continue
        x0 = 0
        clipped = q.loc[lab, "total"] > XMAX * 0.93 + 1e-9
        scale = XMAX * 0.93 / q.loc[lab, "total"] if clipped else 1.0   # off scale: keep each part's share
        for part, colr in (("vehicles", "#2a78d6"), ("staff", "#eb6834"), ("fee", "#8b5cf6")):
            w = q.loc[lab, part] * scale
            if w > 0:
                ax.barh(y, w, left=x0, height=0.72, color=colr)
                x0 += w
        if clipped:                                                 # off scale: label inside the bar
            ax.text(x0 - 0.3, y, f"${q.loc[lab, 'total']:.2f} (off scale, shares kept)", va="center", ha="right",
                    fontsize=7.5, color="white", fontweight="bold")
        else:
            ax.text(x0 + 0.25, y, f"${q.loc[lab, 'total']:.2f}", va="center", fontsize=7.5)
    ax.set(title=c, xlim=(0, XMAX), xlabel="Cost per delivery ($)")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(yy, labels)
axes[0].invert_yaxis()
hd = [plt.Rectangle((0, 0), 1, 1, color=x) for x in ("#2a78d6", "#eb6834", "#8b5cf6")]
fig.legend(hd, ["Vehicles: capital, maintenance, fuel or electricity", "Staff: drivers, remote operators, hand-off",
                "Transit fee paid to the bus agency"], loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.04),
           fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig13_cost_breakdown.png")
plt.close(fig)

# fig14: vehicle miles, vehicle minutes and CO2 per delivery
fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
for ax, (col, ttl, fmt) in zip(axes, (("veh_mi_per_delivery", "Vehicle miles per delivery", "{:.2f}"),
                                      ("veh_min_per_delivery", "Vehicle minutes per delivery", "{:.1f}"),
                                      ("g_co2_per_delivery", "CO2 per delivery (g)", "{:.0f}"))):
    for k, c in enumerate(COUNTIES):
        q = summ[(summ.county == c) & (summ["mode"] != "Mixed")].reset_index(drop=True)
        for y, (_, r) in zip(yy, q.iterrows()):
            v = r.get(col)
            if pd.isna(v) or not r.get("covered"):
                continue
            ax.scatter(v, y + (k - 1) * 0.22, s=22, color=["#2a78d6", "#1baf7a", "#eb6834"][k], zorder=3,
                       label=c if y == yy[0] else None)
    ax.set(title=ttl)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(yy, labels)
axes[0].invert_yaxis()
axes[0].legend(fontsize=8, loc="lower right")
fig.text(0.02, -0.02, "Extra vehicles only: the bus runs anyway, so bus miles and time are not counted. Van modes "
         "include the van; drone and pod modes their flights or trips.", fontsize=7.5, color=INK2)
fig.tight_layout()
fig.savefig(FIG / "fig14_miles_time_co2.png")
plt.close(fig)

# fig15: sensitivity
bds, vds = R("bus_drones_sensitivity.csv"), R("van_drones_sensitivity.csv")
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for c, colr in zip(("Crawford", "Fayette"), ("#2a78d6", "#1baf7a")):
    q = bds[(bds.county == c) & (bds.variant == "LOW") & (bds.spare_boxes_per_trip == 20)]
    axes[0].plot(q.docks_per_bus, q.coverage_pct, "o-", color=colr, label=f"{c}, LOW")
    q = bds[(bds.county == c) & (bds.variant == "MID") & (bds.spare_boxes_per_trip == 20)]
    axes[0].plot(q.docks_per_bus, q.coverage_pct, "s--", color=colr, label=f"{c}, MID")
    for cls, mk in (("LOW", "o-"), ("MID", "s--")):
        q = bds[(bds.county == c) & (bds.variant == cls)
                & (bds.docks_per_bus == BUS_DRONE["docks_per_bus"][cls])].sort_values("spare_boxes_per_trip")
        axes[2].plot(q.spare_boxes_per_trip, q.cost_per_delivery, mk, color=colr, label=f"{c}, {cls}")
axes[0].set(title="Bus + drones: docks per bus", xlabel="Roof docks (drones) per bus", ylabel="Served in one day (%)",
            xticks=[1, 2, 4])
axes[0].legend(fontsize=7)
for c, colr in zip(COUNTIES, ("#2a78d6", "#1baf7a", "#eb6834")):
    q = vds[(vds.county == c) & (vds.variant == "LOW") & (vds.drones_per_van == 4)].sort_values("launch_radius_mi")
    axes[1].plot(q.launch_radius_mi, q.cost_per_delivery, "o-", color=colr, label=c)
axes[1].set(title="Van + drones (LOW, 4 drones): launch radius", xlabel="Launch radius (mi)",
            ylabel="Cost per delivery ($)")
axes[1].legend(fontsize=7)
axes[2].set(title="Bus + drones: spare boxes per trip", xlabel="Spare boxes per bus trip",
            ylabel="Cost per delivery ($)", xticks=[10, 20, 40])
axes[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig15_sensitivity.png")
plt.close(fig)

pd.set_option("display.width", 250)
print(summ[["county", "label", "coverage_pct", "vehicles", "drones", "served_per_vehicle_day", "cost_per_delivery",
            "total_cost_day", "veh_mi_per_delivery", "veh_min_per_delivery", "g_co2_per_delivery",
            "zero_vehicle_reach_pct"]].to_string(index=False))
print(be.to_string(index=False))
print(pd.DataFrame(fee).to_string(index=False))
