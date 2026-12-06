# Rural Food-Assistance Delivery: A Multimodal Comparison

Code for the group term project of 94-845 / 12-645 Smart Cities: Growth with Intelligent Transportation Systems
(Fall 2026). The method and results are in the group's final report.

The project compares five ways of delivering food boxes from a central hub in each county to households in three
largely rural Pennsylvania counties: Crawford, Fayette and Cameron. Each option is simulated on sampled household
locations, the county road network and the published bus timetables of one weekday, for one 16-hour delivery day with
one 5 lb box per household:

- **Van with driver**, the baseline: a driver delivers door to door.
- **Drone from hub**: drones fly from the hub to the households and back.
- **Van + Drones**: a van carries boxes and drones to launch points, and the drones fly the last leg.
- **Bus + Drones**: drones ride fixed-route rural buses on roof docks and fly the last mile from the stops.
- **Bus + Robots**: boxes ride the bus to a stop, and road-going delivery robots take them to the door.

The analysis also covers mixes of these options with vans, two pickup options at volunteer-run sites, a delivery +
pickup hybrid, an equal-coverage comparison and a cost sensitivity analysis.

This repository holds the code for the map creation (the GIS layer of households, bus stops and hubs) and for the
final analysis, which is the scenario `base2_s20` in the code (the report's base case, labeled "Base2 v2" in its
sensitivity figures), together with their outputs: tables, GIS layers, maps and figures. The raw input data and the
group's cost workbook are not included.

## Contents

All scripts are in `analysis/`. File numbers are the project's step numbers. The scripts with the missing numbers are
not included: 01–06 are an earlier statewide model, 22–24 earlier rounds of this analysis, and 08 and 21 figure
scripts. Two of these drew figures in the report: step 08 the reference-aircraft figure, and step 21 the maps of
households served by each option (Figures C1–C3) from the final results.

Map creation:

- `09_gis_households.py`: household points, bus stops with their weekday trips, the hub of each county and road
  distances from the hub.
- `11_restricted_land.py`: state land where drones may not launch or land, and drone flight distances around it.
- `10_gis_maps.py`: county maps, as static PNG and interactive HTML.

Settings:

- `modes_common.py`: the shared settings and assumptions, the final scenario, and the shared helpers (road network,
  drone flights, fleet sizing).
- `params_excel.py`: reads the cost parameters from the group's cost workbook.
- `07_representative_drones.py`: the three representative drone classes (LOW, MID, HIGH). Their prices and sources
  are in `results/representative/prices.json`.

Delivery options:

- `13_mode_van.py`: Van with driver, with tours on the road network, and an autonomous-van variant.
- `12_mode_drone_hub.py`: Drone from hub.
- `15_mode_van_drones.py`: Van + Drones.
- `17_mode_bus_drones.py`: Bus + Drones, on the GTFS timetable.
- `19_mode_bus_robots.py`: Bus + Robots.
- `16_mode_van_hub.py` and `18_mode_bus_hub.py`: the two pickup options, Van + Parcel Hub and Bus + Parcel Hub. A van
  supplies community sites (16), or buses carry the boxes to stops (18), where volunteers hand them out. Step 14
  leaves them out of its comparison.

Comparisons:

- `20_mixed_strategy.py`: mixes in which drones from the hub serve the households they reach and Van with driver or
  Van + Drones (LOW drones) serves the rest, or a bus option serves the households it can within the day and Van with
  driver serves the rest.
- `14_compare_modes.py`: comparison tables, the recommended option per county and the break-even transit fees.
- `25_same_coverage_scenario.py`: equal coverage, comparing each bus option with a van and with Van + Drones on the
  same households.
- `26_pickup_hybrid.py`: delivery + pickup hybrid.
- `27_cost_sensitivity.py`: sensitivity of the costs and of the recommended option (one-at-a-time changes, combined
  settings and switching values).

## Setup

From the repository root, with Python 3.14 (tested with 3.14.7 on macOS; elsewhere matplotlib warns that the
Helvetica Neue font is missing and uses its default):

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data (not included)

The scripts read these inputs from `data/raw/`. In file names, `<county>` is the county name in lower case and
`<FIPS>` is its five-digit county code: 42039 (Crawford), 42051 (Fayette) and 42023 (Cameron). Rows marked
"prepared" are files the team made from the named sources; no script in this repository makes them.

| Path under `data/raw/` | Source |
|---|---|
| `tl_2020_42_tabblock20.zip`, `tl_2020_us_county.zip` | Census TIGER/Line 2020 [blocks for Pennsylvania](https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_42_tabblock20.zip) and [US counties](https://www2.census.gov/geo/tiger/TIGER2020/COUNTY/tl_2020_us_county.zip) |
| `gis/census/tl_2024_<FIPS>_roads.zip` | Census [TIGER/Line 2024 roads](https://www2.census.gov/geo/tiger/TIGER2024/ROADS/) |
| `gis/census/acs5_2024_bg_housing_vehicles_3counties.csv` | Prepared: ACS 2020–2024 5-year estimates by block group (tables B25001, B25002, B25003 and B25044). The code uses `geoid` (12-digit block-group code), `cty` (five-digit county code, e.g. `42039`), `occ` (occupied units), `hh` (households) and `noveh` (households without a vehicle). |
| `gis/usa_structures/usa_structures_<county>_<FIPS>.geojson` | FEMA [USA Structures](https://gis-fema.hub.arcgis.com/pages/usa-structures), queried by county on 25 Nov 2026 |
| `gis/ms_buildings/usbuildings_v2/usbuildings_v2_<county>_<FIPS>.gpkg` | Prepared: [Microsoft US Building Footprints](https://github.com/microsoft/USBuildingFootprints) (Pennsylvania file), cut to each county, with the columns `lon`, `lat` and `area_m2` (square meters) |
| `gis/transit/gtfs_catabus/`, `gis/transit/gtfs_fact/`, `gis/transit/gtfs_rideata/` | GTFS feeds of the [Crawford Area Transportation Authority](https://catabus.rideralerts.com/InfoPoint/gtfs-zip.ashx) (CATA), [Fayette Area Coordinated Transportation](https://fact.rideralerts.com/InfoPoint/gtfs-zip.ashx) (FACT) and the [Area Transportation Authority of North Central Pennsylvania](https://rideata.rideralerts.com/InfoPoint/gtfs-zip.ashx) (ATA, for Cameron), downloaded 25 Nov 2026 and unzipped into these folders (feed versions 20261030, 20260720 and 20261106 in `feed_info.txt`). The code uses the service of 7–11 December 2026 (`REF_WEEK` in step 09, `BUS["day"]` in `modes_common.py`); with a feed that does not cover these dates, change them. |
| `gis/transit/<county>_stops_weekday_trips.csv` | Prepared: an earlier count of weekday trips per stop from the same feeds. Step 09 stops with an error if its own count differs (lines 286–288); without this file, remove that check. |
| `gis/census/food_hub_candidates_geocoded.csv` | Prepared: 8 food-assistance locations from online listings (mostly PA 211), geocoded: five pantries, a food bank warehouse and two agency offices. This is not a complete list of the counties' pantries. The code uses `county` (the county name, e.g. `Crawford`), `name`, `address_in`, `source_url`, `lat` and `lon`. Step 09 adds them to the GIS layer, and steps 16 and 26 use them as candidate pickup sites. |
| `gis/osm/extract/<county>_hub_candidates.gpkg` | Prepared: selected OpenStreetMap features, including every place whose `amenity` tag has one of the values below, from the [Geofabrik extract for Pennsylvania](https://download.geofabrik.de/north-america/us/pennsylvania/) (downloaded 25 Nov 2026). Steps 16 and 26 use the columns `name` and `amenity` and keep the values `place_of_worship`, `fire_station`, `post_office`, `library`, `community_centre`, `townhall` and `social_facility`. |
| `gis/lands/` | State Game Lands (PA Game Commission) and State Parks, State Forests and Wild and Natural Areas (PA Department of Conservation and Natural Resources, DCNR), from the map services of [PASDA](https://www.pasda.psu.edu/) (Pennsylvania Spatial Data Access). The team's copies are from 28 Nov 2026; step 11 downloads the current layers if they are missing. |
| `params/Modal_Cost_Parameters_PA_2026.xlsx` | The group's cost workbook, which is not public. The report gives the values the code takes from it (section Ground Vehicle and Transit Models, and Table D1 in Appendix D with the Low and High values). `params_excel.py` reads its `Parameters` sheet (Low, Base and High columns) by mode and parameter name; the `X[...]` lookups in the code name the rows. Step 07 and steps 12 to 27 cannot run without it. |

The static maps also load Esri basemap tiles at run time, through `contextily`.

## How to run

Run the commands from `analysis/`.

**1. Map creation.** It needs only the GIS inputs above, not the cost workbook.

```bash
python 09_gis_households.py    # household points, bus stops, hubs, road distances
python 11_restricted_land.py   # restricted land and drone distances around it
python 10_gis_maps.py          # county maps
```

**2. Final analysis (Base2 v2).** `modes_common.py` keeps the settings of the first model version as its default
(the scenario `base`, whose values the report marks "(base model)") and defines the final settings as the scenario
`base2_s20`, so set `MODES_SCENARIO` first. Without it, the scripts use a $9.70 transit fee per box (the workbook's
Base value), 2 minutes per drone drop, 2 roof docks per bus, 1 remote supervisor per 5 vehicles and no bus options in
the mixes, and they write to `results/modes/` and `figures/`.

```bash
export MODES_SCENARIO=base2_s20
python 07_representative_drones.py   # drone classes; every later step reads them
python 12_mode_drone_hub.py
python 13_mode_van.py
python 15_mode_van_drones.py
python 16_mode_van_hub.py
python 17_mode_bus_drones.py
python 18_mode_bus_hub.py
python 19_mode_bus_robots.py
python 20_mixed_strategy.py          # reads the outputs of 12, 17 and 19
python 14_compare_modes.py           # reads the outputs of 12, 13, 15, 17, 19 and 20
python 25_same_coverage_scenario.py  # reads the outputs of 17 and 19
python 26_pickup_hybrid.py           # all three counties; its map reads the outputs of 16
python 27_cost_sensitivity.py        # all three counties
```

Steps 26 and 27 re-run the delivery options for every setting and take the longest. Run without arguments, each does
all three counties, then merges the results and draws the figures. To split one of them over processes, run it once
per county with `--county` (`Crawford`, `Fayette` or `Cameron`), then once with `--plot`, which merges the parts into
the final tables and draws the figures. Every run needs the scenario, for example
`MODES_SCENARIO=base2_s20 python 27_cost_sensitivity.py --county Crawford`. Step 27 can also split each county:
`--county Crawford --chunk i/n` runs every n-th setting starting at setting i; run every i from 0 to n-1 (for example
`--chunk 0/4` to `--chunk 3/4`). Step 27 merges every file in `results/modes_base2_s20/sensitivity_parts/` (with
`--plot`, and at the end of any run without `--county`), so empty that folder before you start step 27 again, but not
between the parts of one split.

## Outputs

The repository holds the outputs of the final run; running a script writes over them.

- `data/processed/gis/`: `houses.csv` (the sampled households: synthetic points on real buildings, not program
  participants), `stops.csv`, `hubs.csv`, `pantries.csv`, and `three_counties.gpkg` with every layer (for QGIS or
  ArcGIS); also `results/gis_summary.json` and `results/gis_validation.csv`.
- `maps/`: the county maps, as PNG and interactive HTML.
- `results/representative/`: the drone classes (`drone_classes.csv` and `model_meta.json`), next to the input
  `prices.json`.
- `results/modes_base2_s20/`: the tables of every step. Examples: `summary.csv` (coverage, fleet, cost and emissions
  of each option), `suggested.csv` (every candidate option per county, with the recommended one flagged),
  `break_even.csv`, `same_coverage.csv`, `pickup_hybrid.csv`, `pickup_sites_used.csv` and the `sensitivity_*.csv`
  files. The parts that split runs of steps 26 and 27 write are not included.
- `figures/base2_s20/`: the figures that steps 12, 14, 26 and 27 draw from their results.

Outputs with data derived from OpenStreetMap (the pickup sites) or Microsoft Building Footprints (some household
locations) are shared under the Open Database License (ODbL); OpenStreetMap data © OpenStreetMap contributors. The
maps credit their Esri and OpenStreetMap basemap tiles.

## Method notes

### GIS layer (map creation)

1. **Households.** 10% of occupied households (ACS 2020–2024, table B25002): 3,384 in Crawford, 5,518 in Fayette and
   222 in Cameron. Each block group's households are spread over its 2020 Census blocks in proportion to estimated
   occupied units, and the count per block comes from systematic sampling (random seed 12645 plus the county FIPS
   code).
2. **Locations.** Random residential buildings from FEMA USA Structures in each block. Where a block has too few,
   multi-family buildings are repeated, then house-sized Microsoft footprints (75–450 m²) are used, then larger
   Microsoft footprints are repeated, then a point beside a secondary or local road, and last a random point in the
   block.
3. **Hub.** The weighted geometric median of all occupied households, moved to the busiest bus stop within 2 miles
   that is served on all five weekdays: Downtown Mall in Meadville, Uniontown Hub, and 4th and Spruce in Emporium.
   Every option starts from this hub.
4. **Bus stops.** Trips per stop on each weekday of the week of 7 December 2026, from the agencies' GTFS feeds. The
   bus options run on the timetable of Wednesday 9 December 2026, from 06:00 to 22:00.
5. **Road distances.** Shortest paths over the county's TIGER 2024 roads.
6. **Restricted land.** State Game Lands, State Parks and State Forest Wild and Natural Areas, from PASDA. Drones may
   not launch, land or be operated from this land without permission (58 Pa. Code § 135.41(c)(23) for game lands;
   DCNR policies for the other two). Flying over it is not clearly banned, but as a project assumption drones avoid
   it: flights from the hub go around it (step 11), and drones from a van launch point or a bus stop serve only
   households whose straight leg from there avoids it. Legs between two drops of one flight are straight lines and
   are not checked against it. Households inside it get no drone delivery, and Drone from hub also leaves out the 13
   households in pockets it encloses. Other State Forest land is treated as open to drones. Federal land (Fort
   Necessity, Friendship Hill, Erie National Wildlife Refuge, Army Corps lake land) is not included.

### Settings

Most settings in `modes_common.py` and `07_representative_drones.py` carry a source tag: `[X]` the group's cost
workbook (Base column), `[S]` manufacturer specification, `[F]` FAA document, `[P]` government or peer-reviewed
source, `[M]` marketing claim, `[A]` assumption, `[D]` team decision. The scenario `base2_s20` changes the defaults
listed under "How to run" to a $0.50 transit fee per box, 30 seconds per drone drop, 5 roof docks per bus and
1 remote supervisor per 20 drones (from the hub or on buses), robots or autonomous vans (in Van + Drones the driver
launches the drones), and it also tries the bus options in the mixes. These overrides are in `SCENARIOS` at the end
of `modes_common.py`; values and output folders in the comments and docstrings are the defaults unless they name a
scenario. The comments call the workbook the "cost Excel" or "cost sheet" and cite team documents that are not
public; the report describes the same method.
