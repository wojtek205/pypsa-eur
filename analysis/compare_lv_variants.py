"""
Compare grid connection variants A / B / C (with and without VIPV) for Denmark 2050.

Save as:  pypsa-eur/analysis/compare_lv_variants.py
Run with: pixi run python analysis/compare_lv_variants.py

  A = all chargers on the low-voltage bus (shared distribution grid)
  B = buses + trucks: own grid connection from high voltage (own cost + losses)
  C = buses + trucks: chargers directly on the high-voltage bus

Also compares the old runs (dk-2050-base / dk-2050-vipv, no V2G cost) with variant A
(V2G cost 1 EUR/MWh), to show what the V2G cost alone changes.

Output: results/lv_variants/table_lv_variants.txt (tab-separated, paste into Excel)
        results/lv_variants/grid_capacity.png, results/lv_variants/vipv_saving.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pypsa

RUNS = {  # column label -> run name
    "base old": "dk-2050-base",
    "VIPV old": "dk-2050-vipv",
    "base A": "dk-2050-base-lvA",
    "VIPV A": "dk-2050-vipv-lvA",
    "base B": "dk-2050-base-lvB",
    "VIPV B": "dk-2050-vipv-lvB",
    "base C": "dk-2050-base-lvC",
    "VIPV C": "dk-2050-vipv-lvC",
}
OUT = Path("results") / "lv_variants"
OUT.mkdir(parents=True, exist_ok=True)


def load(run):
    files = sorted((Path("results") / run / "networks").glob("*.nc"))
    if not files:
        return None
    print(f"Loading {run}")
    return pypsa.Network(files[-1])


def forward(n, mask):
    """Links matching mask, without the '-reversed' copies (capacity counted once)."""
    return n.links[mask & ~n.links.index.str.endswith("-reversed")]


def gwh(n, df):
    return df.mul(n.snapshot_weightings.generators, axis=0).sum().sum() / 1e3


def metrics(n):
    r = {}
    r["System cost [M EUR/yr]"] = n.objective / 1e6
    dg = forward(n, n.links.carrier == "electricity distribution grid")
    r["Distribution grid [GW]"] = dg.p_nom_opt.sum() / 1e3
    r["Distribution grid cost [M EUR/yr]"] = (dg.p_nom_opt * dg.capital_cost).sum() / 1e6
    own = forward(n, n.links.carrier.str.endswith("grid connection"))
    r["Own fleet connections (B) [GW]"] = own.p_nom_opt.sum() / 1e3
    r["Own fleet connections cost [M EUR/yr]"] = (own.p_nom_opt * own.capital_cost).sum() / 1e6
    r["Grid cost total [M EUR/yr]"] = r["Distribution grid cost [M EUR/yr]"] + r["Own fleet connections cost [M EUR/yr]"]

    # losses in distribution grid + own connections: p0 + p1 summed over both directions
    lossy = n.links.index[
        n.links.carrier.isin(["electricity distribution grid"]) | n.links.carrier.str.endswith("grid connection")
    ]
    r["Grid losses [GWh]"] = gwh(n, n.links_t.p0[lossy] + n.links_t.p1[lossy])

    # charging per bus type of the charger (where does the energy come from?)
    chargers = n.links[n.links.carrier.str.endswith("charger") & ~n.links.carrier.str.contains("battery")]
    p = n.links_t.p0[chargers.index]
    kind = n.buses.carrier.reindex(chargers.bus0).values
    for k, label in [("low voltage", "LV"), ("AC", "HV")]:
        r[f"Charging from {label} bus [TWh]"] = gwh(n, p.loc[:, kind == k]) / 1e3
    r["Charging via own connection [TWh]"] = gwh(n, p.loc[:, pd.Series(kind).str.endswith("grid connection").values]) / 1e3

    v2g = n.links[n.links.carrier.str.endswith("V2G")]
    r["V2G [GWh]"] = gwh(n, -n.links_t.p1[v2g.index])
    price = n.buses_t.marginal_price
    v2g_price = price[v2g.bus1.values].values
    r["V2G at zero price [GWh]"] = gwh(n, (-n.links_t.p1[v2g.index]).where(v2g_price <= 1.0, 0.0))

    hv = n.buses.index[n.buses.carrier == "AC"]
    lv = n.buses.index[n.buses.carrier == "low voltage"]
    r["Mean price HV [EUR/MWh]"] = price[hv].mean().mean()
    r["Mean price LV [EUR/MWh]"] = price[lv].mean().mean()
    vipv = n.generators.index[n.generators.carrier.str.startswith("VIPV")]
    r["VIPV used [GWh]"] = gwh(n, n.generators_t.p[vipv]) if len(vipv) else 0.0
    return r


data = {}
for label, run in RUNS.items():
    n = load(run)
    if n is None:
        print(f"  skipping {run}: not found")
        continue
    data[label] = metrics(n)

table = pd.DataFrame(data)
# VIPV effect per variant
for v in ["old", "A", "B", "C"]:
    if f"base {v}" in table and f"VIPV {v}" in table:
        table.loc["VIPV saving [M EUR/yr]", f"VIPV {v}"] = table.at["System cost [M EUR/yr]", f"base {v}"] - table.at["System cost [M EUR/yr]", f"VIPV {v}"]
        table.loc["VIPV grid change [GW]", f"VIPV {v}"] = table.at["Distribution grid [GW]", f"VIPV {v}"] - table.at["Distribution grid [GW]", f"base {v}"]

table = table.round(2)
with open(OUT / "table_lv_variants.txt", "w") as f:
    f.write("Grid connection variants, Denmark 2050 (tab-separated)\n\n")
    f.write(table.to_csv(sep="\t"))
print("\n" + table.to_string())

# plot 1: grid capacity per variant (distribution grid + own connections)
cols = [c for c in table.columns if c.startswith("base") or c.startswith("VIPV")]
fig, ax = plt.subplots(figsize=(9, 4))
table.loc[["Distribution grid [GW]", "Own fleet connections (B) [GW]"], cols].T.plot.bar(stacked=True, ax=ax, rot=0, color=["#7f7f7f", "#c7c7c7"])
ax.set_ylabel("GW")
ax.set_title("Grid capacity built by the model")
fig.tight_layout()
fig.savefig(OUT / "grid_capacity.png", dpi=150)
plt.close(fig)

# plot 2: VIPV saving per variant
if "VIPV saving [M EUR/yr]" in table.index:
    s = table.loc["VIPV saving [M EUR/yr]"].dropna()
    fig, ax = plt.subplots(figsize=(6, 4))
    s.plot.bar(ax=ax, rot=0, color="#ff7f0e")
    ax.set_ylabel("M EUR/yr")
    ax.set_title("System cost saving from VIPV, per variant")
    fig.tight_layout()
    fig.savefig(OUT / "vipv_saving.png", dpi=150)
    plt.close(fig)

print(f"\nDone! Open: {OUT}")