"""Group cost Excel (data/raw/params/Modal_Cost_Parameters_PA_2026.xlsx): reader and the values shared by every mode.
Used by step 07 (drone operator wage) and modes_common (all modes). Tag [X] = this Excel, Base column."""
from pathlib import Path

import openpyxl

XLSX = Path(__file__).resolve().parents[1] / "data" / "raw" / "params" / "Modal_Cost_Parameters_PA_2026.xlsx"


def excel_params(col="Base"):
    """{(mode, parameter): value} from the Parameters sheet; col is 'Low', 'Base' or 'High'."""
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Parameters"]
    rows = list(ws.iter_rows(values_only=True))
    h = next(i for i, r in enumerate(rows) if r[0] == "Mode")
    j = list(rows[h]).index(col)
    return {(r[0], r[1]): r[j] for r in rows[h + 1:] if r[0] and r[1] and isinstance(r[j], (int, float))}


X = excel_params("Base")
BENEFITS = X[("Labor – all", "Benefits multiplier (wage → employer cost)")]
# Remote supervision: Excel Base wage x benefits; [D] 2026-11-29 also used for drone operators
REMOTE = dict(wage=X[("Remote supervision", "Remote supervisor wage")] * BENEFITS,
              wage_base=X[("Remote supervision", "Remote supervisor wage")], benefits=BENEFITS,
              veh_per_remote=X[("Remote supervision", "Vehicles per remote supervisor")])
