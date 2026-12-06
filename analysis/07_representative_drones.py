"""Step 7 - Representative drone models (draft v5).

Defines the three representative drone classes from published vehicle statistics and the shared drone parameters.
v5 (29 Nov 2026): multi-drop flights - each class carries floor(payload / 5 lb) boxes per flight (LOW 1, MID 2,
HIGH 13) and drops them one by one; operator wage = the group cost Excel's remote-supervision wage x benefits.
County results (coverage, flights, fleet, cost per delivery) are computed in step 12 on the GIS households and the
methodology figure (fig9) is drawn there.

Simplifications (listed as limitations in the methodology doc): range is the manufacturer's range at full payload for
the whole flight; no battery reserve, winter loss, charging loss, battery replacement or weather downtime.

Source tags: [S] manufacturer spec, [F] FAA document, [P] peer-reviewed / government, [M] marketing claim,
[A] assumption, [D] team decision, [X] group cost Excel (Base column).
"""
import json
from pathlib import Path

import pandas as pd

from params_excel import REMOTE, X

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "representative"
OUT.mkdir(parents=True, exist_ok=True)
MI = 1.609344
PRICES = json.load(open(OUT / "prices.json"))

# w_max lb, R_spec mi (round trip at full payload), v mph, B Wh
DRONES = {
    "LOW": dict(label="Wing 8000-A type", w_max=5.0, R_spec=12.0, v=59.0, B=610.0,
                src="5 lb, 59 mph [F]; 12 mi round trip [M]; battery from similar drones (54 Wh/kg x 11.3 kg)"),
    "MID": dict(label="Matternet M3 type", w_max=11.0, R_spec=32 / MI, v=72 / MI, B=1050.0,
                src="5 kg (11 lb), 72 km/h, 32 km max range [S]; battery from similar drones (50 Wh/kg x 21 kg)"),
    "HIGH": dict(label="DJI FlyCart 30 type", w_max=66.1, R_spec=16 / MI, v=15 * 3.6 / MI, B=3968.8,
                 src="30 kg, 16 km at 30 kg, 15 m/s, 2 x 1,984 Wh [S]"),
}
for k, d in DRONES.items():
    d["P_drone"] = PRICES[k]["drone_usd"]

P = dict(
    W=5.0,            # [D] lb delivered to each household (group decision, 26 Nov 2026)
    T_day=16.0,       # [D] hours in the delivery day (16 h, group decision 29 Nov 2026)
    t_d=2.0,          # [A] min per drop: lowering the package (and take-off/landing) (Wing hovers ~30 s [F])
    t_turn=2.0,       # [A] min to reload and swap the battery between flights
    c_op=round(REMOTE["wage"], 2),   # [X][D] $/h remote operator: Excel remote-supervision wage x benefits
    H_life=2000.0,    # [A] flight hours over a drone's life
    c_e=X[("Energy", "Electricity for charging")],   # [X] $/kWh, PA commercial
    g_grid=293.0,     # [P][D] g CO2/kWh, eGRID2023 PA average
)

cls = []
for k, d in DRONES.items():
    boxes = int(d["w_max"] // P["W"])
    assert boxes >= 1, "W must fit in one flight"
    cls.append(dict(drone_class=k, label=d["label"], w_max_lb=d["w_max"], boxes_per_flight=boxes,
                    R_spec_mi=round(d["R_spec"], 1), radius_mi=round(d["R_spec"] / 2, 1), v_mph=round(d["v"]),
                    B_wh=d["B"], P_drone=d["P_drone"], wh_per_mi=round(d["B"] / d["R_spec"], 1),
                    source=d["src"], price_note=PRICES[k]["note"]))
classes = pd.DataFrame(cls)
classes.to_csv(OUT / "drone_classes.csv", index=False)
for stale in ("capacity.csv", "per_flight.csv"):           # v4 per-distance tables replaced by step 12 results
    (OUT / stale).unlink(missing_ok=True)
json.dump(dict(params=P, c_op_note=f"Excel remote supervisor ${REMOTE['wage_base']}/h x benefits {REMOTE['benefits']}"),
          open(OUT / "model_meta.json", "w"), indent=2)
pd.set_option("display.width", 200)
print(classes.drop(columns=["source", "price_note"]).to_string(index=False))
print(P)
