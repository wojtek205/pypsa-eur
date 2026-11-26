"""
Check the driving-demand profiles per fleet: OLD run (all fleets follow the car curve)
vs NEW run (own BASt traffic profile per fleet).

Run from the pypsa-eur folder:   python analysis/check_fleet_profiles.py

Output (in analysis/plots/check_fleet_profiles/):
  01_avg_weekday.png   average weekday driving demand per fleet, old vs new (MW)
  02_avg_week.png      average week (Mon-Sun) per fleet, old vs new, normalised
  energy_check.txt     energy per fleet old vs new (must be equal) - tab separated
"""

import glob
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pypsa

RUNS = {
    "old (car curve)": "dk-hd-base-2030-jun",
    "new (own profile)": "dk-hd-traffic-2030-jun",
}
FLEETS = {  # fleet -> load carrier
    "car": "land transport EV",
    "van": "land transport van EV",
    "bus": "land transport bus EV",
    "truck": "land transport truck EV",
}
TIMEZONE = "Europe/Copenhagen"
OUT = Path("analysis/plots/check_fleet_profiles")
OUT.mkdir(parents=True, exist_ok=True)


def load_network(run):
    files = glob.glob(f"results/{run}/networks/*.nc")
    if not files:
        raise FileNotFoundError(f"No network in results/{run}/networks/ - run it first.")
    return pypsa.Network(files[0])


def demand_per_fleet(n):
    """Driving demand per fleet [MW], index in local time."""
    loads = n.loads_t.p_set
    df = pd.DataFrame(
        {
            fleet: loads[n.loads.index[n.loads.carrier == carrier]].sum(axis=1)
            for fleet, carrier in FLEETS.items()
        }
    )
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC").tz_convert(TIMEZONE)
    return df


demand, energy = {}, {}
for label, run in RUNS.items():
    n = load_network(run)
    demand[label] = demand_per_fleet(n)
    w = n.snapshot_weightings.generators.values
    energy[label] = demand[label].mul(w, axis=0).sum() / 1e3  # GWh

# --- 1. energy check: shapes change, energy must not ---------------------------------
table = pd.DataFrame(energy).round(2)
table["difference [%]"] = (
    100 * (table.iloc[:, 1] - table.iloc[:, 0]) / table.iloc[:, 0]
).round(2)
table.index.name = "fleet (GWh)"
table.to_csv(OUT / "energy_check.txt", sep="\t")
print("\nEnergy per fleet in the modelled period (should be equal, except rounding):")
print(table.to_csv(sep="\t"))

# --- 2. average weekday (Mon-Fri), MW ---------------------------------------------------
styles = {"old (car curve)": "--", "new (own profile)": "-"}
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, fleet in zip(axes.flat, FLEETS):
    for label, df in demand.items():
        wd = df[df.index.weekday < 5][fleet]
        ax.plot(range(24), wd.groupby(wd.index.hour).mean(), styles[label], lw=2, label=label)
    ax.set_title(f"{fleet}: average weekday")
    ax.set_xlabel("Hour of day (local time)")
    ax.set_ylabel("Driving demand [MW]")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("Driving demand per fleet: old (dashed) vs new (solid)")
fig.tight_layout()
fig.savefig(OUT / "01_avg_weekday.png", dpi=130)

# --- 3. average week, normalised (mean = 1), new run only + old car curve ---------------
fig, ax = plt.subplots(figsize=(13, 5))
for fleet in FLEETS:
    df = demand["new (own profile)"][fleet]
    week = df.groupby([df.index.weekday, df.index.hour]).mean()
    ax.plot(range(len(week)), (week / week.mean()).values, lw=1.5, label=f"{fleet} (new)")
old = demand["old (car curve)"]["truck"]
week = old.groupby([old.index.weekday, old.index.hour]).mean()
ax.plot(range(len(week)), (week / week.mean()).values, "k--", lw=1, label="all fleets (old)")
ax.set_xticks(range(0, 169, 24))
ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", ""])
ax.set_ylabel("Demand relative to mean [-]")
ax.set_title("Average week per fleet (new run), normalised")
ax.grid(alpha=0.3)
ax.legend(ncol=5)
fig.tight_layout()
fig.savefig(OUT / "02_avg_week.png", dpi=130)

print(f"Plots saved in {OUT}/")