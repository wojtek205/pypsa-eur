"""
V2G check: do vehicles charge from the grid and do V2G at the same time?

Save as:  pypsa-eur/analysis/v2g_check.py
Run with: pixi run python analysis/v2g_check.py

"Charging" here is GRID charging only (the charger link). VIPV is not counted.
Everything is checked PER NODE: summing over the 5 nodes would mix up "node A charges
while node B does V2G" (which is fine) with real simultaneous charging and V2G at one node.

Output: results/v2g_check/
  table_v2g_check.txt/.csv   per fleet and run: hours and energy in each state, V2G at zero prices
  states_per_month_<fleet>.png   share of node-hours per state (always adds up to 100 %)
  overlap_vs_price_<fleet>.png   where simultaneous hours sit on the price scale
  v2g_by_price_<fleet>.png       share of V2G energy in each price band (is V2G done when prices are high?)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

RUNS = {  # label -> run name
    "2030 base": "dk-hd-traffic-2030-fy",
    "2030 VIPV": "dk-hd-traffic-vipv-2030-fy-d075-e100",
    "2050 base": "dk-2050-base",
    "2050 VIPV": "dk-2050-vipv",
}
FLEETS = {"car": ("BEV charger", "V2G"), "van": ("van charger", "van V2G")}
ZERO_PRICE = 1.0  # EUR/MWh: hours at or below this count as "zero price"
TIMEZONE = "Europe/Copenhagen"
OUT = Path("results") / "v2g_check"
OUT.mkdir(parents=True, exist_ok=True)
PRICE_BINS = [-np.inf, ZERO_PRICE, 50, 100, 300, np.inf]  # EUR/MWh, for "V2G by price level"
PRICE_LABELS = ["0 (free)", "1-50", "50-100", "100-300", ">300"]
STATE_COLORS = {"charging only": "tab:cyan", "V2G only": "tab:red", "both at once": "black", "idle": "lightgrey"}


def load(run):
    folder = Path("results") / run / "networks"
    files = sorted(folder.glob("solved_*.nc")) or sorted(folder.glob("*.nc"))
    if not files:
        raise FileNotFoundError(f"No solved network in {folder}")
    print(f"Loading {run}")
    return pypsa.Network(files[-1])


def per_node(n, charger_carrier, v2g_carrier):
    """Grid charging, V2G (both MW, grid side) and the local price, one column per node."""
    loc = n.buses.location
    ch = n.links[n.links.carrier == charger_carrier]
    v2g = n.links[n.links.carrier == v2g_carrier]
    charge = n.links_t.p0[ch.index].T.groupby(ch.bus1.map(loc).values).sum().T
    discharge = (-n.links_t.p1[v2g.index]).T.groupby(v2g.bus0.map(loc).values).sum().T
    price = n.buses_t.marginal_price[ch.bus0.values].T.groupby(ch.bus1.map(loc).values).mean().T
    nodes = charge.columns.intersection(discharge.columns)
    cap = ch.p_nom_opt.groupby(ch.bus1.map(loc).values).sum()[nodes]
    return charge[nodes], discharge[nodes], price[nodes], cap


rows, monthly, overlap_prices, v2g_bins = {}, {}, {}, {}
for label, run in RUNS.items():
    if not (Path("results") / run).exists():
        print(f"  skipping {run}: not found")
        continue
    n = load(run)
    w = n.snapshot_weightings.generators
    for fleet, (c_car, v_car) in FLEETS.items():
        charge, discharge, price, cap = per_node(n, c_car, v_car)
        if charge.empty:
            continue
        eps = 1e-4 * cap  # below 0.01 % of the node's charger capacity counts as zero
        c_on, d_on = charge.gt(eps, axis=1), discharge.gt(eps, axis=1)
        both = c_on & d_on
        states = {
            "charging only": c_on & ~d_on,
            "V2G only": d_on & ~c_on,
            "both at once": both,
            "idle": ~c_on & ~d_on,
        }
        wsum = lambda df: df.mul(w, axis=0).sum().sum() / 1e3  # noqa: E731  GWh
        overlap = np.minimum(charge, discharge).where(both, 0.0)  # energy charged and sent back at once
        v2g_total = wsum(discharge)
        zero = price.le(ZERO_PRICE)
        rows[f"{fleet} | {label}"] = {
            "Node-hours charging only [%]": 100 * states["charging only"].values.mean(),
            "Node-hours V2G only [%]": 100 * states["V2G only"].values.mean(),
            "Node-hours both at once [%]": 100 * both.values.mean(),
            "Node-hours idle [%]": 100 * states["idle"].values.mean(),
            "V2G energy [GWh]": v2g_total,
            "V2G in 'both' hours [GWh]": wsum(discharge.where(both, 0.0)),
            "Cycled energy (charge = V2G at once) [GWh]": wsum(overlap),
            "Cycled share of V2G [%]": 100 * wsum(overlap) / v2g_total if v2g_total else np.nan,
            "V2G at zero price [GWh]": wsum(discharge.where(zero, 0.0)),
            "Share of 'both' hours at zero price [%]": 100 * (both & zero).values.sum() / max(both.values.sum(), 1),
            "Losses from cycling [GWh]": wsum(overlap) * (1 / 0.81 - 1),  # 90 % in, 90 % out
            # what price do the vehicles pay / earn? (energy-weighted, local low-voltage price)
            "Avg price paid for grid charging [EUR/MWh]": wsum(charge * price) / max(wsum(charge), 1e-9),
            "Avg price earned by V2G [EUR/MWh]": wsum(discharge * price) / max(v2g_total, 1e-9),
        }
        binned = pd.cut(price.stack(), PRICE_BINS, labels=PRICE_LABELS)
        v2g_by_bin = discharge.mul(w, axis=0).stack().groupby(binned, observed=False).sum() / 1e3
        hours_by_bin = binned.value_counts(normalize=True).reindex(PRICE_LABELS) * 100
        for b in PRICE_LABELS:
            rows[f"{fleet} | {label}"][f"V2G at price {b} [% of V2G]"] = 100 * v2g_by_bin[b] / max(v2g_total, 1e-9)
            rows[f"{fleet} | {label}"][f"Hours at price {b} [% of node-hours]"] = hours_by_bin[b]
        v2g_bins[(fleet, label)] = 100 * v2g_by_bin / max(v2g_total, 1e-9)
        idx = pd.DatetimeIndex(charge.index).tz_localize("UTC").tz_convert(TIMEZONE)
        month_share = pd.DataFrame(
            {s: pd.Series(df.values.mean(axis=1), index=idx.month).groupby(level=0).mean() * 100 for s, df in states.items()}
        )
        monthly[(fleet, label)] = month_share
        overlap_prices[(fleet, label)] = price.values[both.values]

table = pd.DataFrame(rows)
table.round(2).to_csv(OUT / "table_v2g_check.txt", sep="\t")
table.to_csv(OUT / "table_v2g_check.csv")
print("\n=== V2G check (per node, grid charging only) ===")
print(table.round(2).to_string())

# plot 1: states per month, always 100 %
for fleet in FLEETS:
    labels = [lab for (f, lab) in monthly if f == fleet]
    if not labels:
        continue
    fig, axes = plt.subplots(1, len(labels), figsize=(4.2 * len(labels), 4), sharey=True, squeeze=False)
    for ax, lab in zip(axes[0], labels):
        m = monthly[(fleet, lab)]
        m.plot.bar(stacked=True, ax=ax, color=[STATE_COLORS[s] for s in m.columns], width=0.8, legend=False)
        ax.set_xticklabels(list("JFMAMJJASOND"), rotation=0)
        ax.set_title(f"{fleet}s, {lab}")
        ax.set_ylim(0, 100)
        ax.set_xlabel("Month")
    axes[0][0].set_ylabel("% of node-hours")
    axes[0][-1].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"{fleet.capitalize()}s: grid charging and V2G per node and hour (black = both at the same time)")
    fig.tight_layout()
    fig.savefig(OUT / f"states_per_month_{fleet}.png", dpi=150)
    plt.close(fig)

# plot 2: prices in the hours with simultaneous charging and V2G
for fleet in FLEETS:
    data = {lab: p for (f, lab), p in overlap_prices.items() if f == fleet and len(p)}
    if not data:
        continue
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(list(data.values()), bins=np.linspace(0, 200, 41), label=list(data.keys()), stacked=False)
    ax.set_xlabel("Local electricity price [EUR/MWh] (above 200 not shown)")
    ax.set_ylabel("Node-hours with charging AND V2G")
    ax.set_title(f"{fleet.capitalize()}s: at what prices does simultaneous charging and V2G happen?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"overlap_vs_price_{fleet}.png", dpi=150)
    plt.close(fig)

# plot 3: at what price level does V2G happen? (share of each run's V2G energy)
for fleet in FLEETS:
    data = pd.DataFrame({lab: v for (f, lab), v in v2g_bins.items() if f == fleet})
    if data.empty:
        continue
    ax = data.T.plot.bar(stacked=True, figsize=(8, 4), colormap="RdYlGn_r", rot=0)
    ax.set_ylabel("% of yearly V2G energy")
    ax.set_title(f"{fleet.capitalize()}s: V2G energy by local electricity price [EUR/MWh]")
    ax.legend(title="price", fontsize=8, bbox_to_anchor=(1.0, 1.0), loc="upper left")
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / f"v2g_by_price_{fleet}.png", dpi=150)
    plt.close(ax.figure)

print(f"\nDone! Open: {OUT}")