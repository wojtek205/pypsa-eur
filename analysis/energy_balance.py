"""
Electricity balance plots: where Denmark's electricity comes from and where it goes, hour by hour.

Save as:  pypsa-eur/analysis/energy_balance.py
Run with: pixi run python analysis/energy_balance.py                      (2050 base vs VIPV)
          pixi run python analysis/energy_balance.py dk-hd-traffic-2030-fy dk-hd-traffic-vipv-2030-fy-d075-e100

What is shown
  All electricity buses (high voltage "AC" + "low voltage") of all nodes are added up, so the
  plot is one balance for the whole country. Above zero = supply, below zero = demand.
  Every hour, supply and demand are equal (the script checks this and prints the gap).

  VIPV does not feed the grid: it charges the vehicle battery directly. To still show it,
  VIPV is drawn as supply AND added to the charging of its fleet. So "car charging" =
  grid charging + VIPV, and the balance still closes.

  V2G is shown as supply, separately from charging. In hours with zero prices the model can
  charge and do V2G at the same node at once (lumped fleet, losses are free); see v2g_check.py.

Output: results/energy_balance/
  balance_<period>.png        one panel per run + a price panel (same colours in every plot)
                              price panel: HV = transmission bus (wind, utility PV, power plants);
                              LV = distribution bus (households, rooftop PV, chargers, heat pumps).
                              LV is higher when the distribution grid is full (its shadow price).
  table_annual_balance.txt/.csv   yearly supply and demand per group [TWh]
  table_monthly_difference.txt    month by month: what changes between the two runs [TWh]
"""

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pypsa

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
DEFAULT_RUNS = {"2050 base": "dk-2050-base", "2050 VIPV": "dk-2050-vipv"}
PERIODS = {  # name -> (start, end), local time; end is excluded
    "winter_week": ("2013-01-07", "2013-01-14"),
    "summer_week": ("2013-06-03", "2013-06-10"),
    "winter_month": ("2013-01-01", "2013-02-01"),
    "summer_month": ("2013-06-01", "2013-07-01"),
}
TIMEZONE = "Europe/Copenhagen"
ELEC_BUS_CARRIERS = ["AC", "low voltage"]
OUT = Path("results") / "energy_balance"

# Fleets: charger carrier and VIPV carrier (VIPV is added to its fleet's charging)
FLEETS = {
    "car": ("BEV charger", "VIPV"),
    "van": ("van charger", "VIPV van"),
    "bus": ("bus charger", "VIPV bus"),
    "truck": ("truck charger", "VIPV truck"),
}

# Groups, checked from top to bottom: (group name, colour, exact carriers, regex on carrier)
# Supply groups first, then demand groups; this is also the stacking order in the plot.
GROUPS = [
    ("onshore wind", "#235ebc", [], r"^onwind"),
    ("offshore wind", "#6895dd", [], r"^offwind"),
    ("utility PV", "#f9d002", ["solar", "solar-hsat"], None),
    ("rooftop PV", "#ffea80", ["solar rooftop"], None),
    ("VIPV", "#ff7f0e", [c[1] for c in FLEETS.values()], None),
    ("hydro", "#298c81", ["hydro", "ror", "PHS"], None),
    ("thermal plants (CHP, gas, biomass)", "#8c564b", [], r"CHP|OCGT|CCGT|biomass|oil|coal|lignite|nuclear|waste"),
    ("fuel cell / H2 turbine", "#c251ae", [], r"[Ff]uel [Cc]ell|H2 turbine|H2 OCGT|H2 CCGT"),
    ("V2G", "#d62728", ["V2G", "van V2G"], None),
    ("batteries (net)", "#ace37f", [], r"battery (dis)?charger"),
    ("electricity demand", "#110d63", [], r"electricity$"),  # loads: households, industry, ...
    ("car charging", "#1f77b4", ["BEV charger"], None),
    ("van charging", "#17becf", ["van charger"], None),
    ("bus charging", "#2ca02c", ["bus charger"], None),
    ("truck charging", "#9467bd", ["truck charger"], None),
    ("heat pumps & heaters", "#e377c2", [], r"heat pump|resistive heater"),
    ("electrolysis", "#ff29d9", [], r"Electrolysis"),
    ("grid losses", "#bbbbbb", ["electricity distribution grid", "DC", "AC"], r"grid connection$"),
]
COLORS = {g[0]: g[1] for g in GROUPS} | {"other": "#7f7f7f"}
ORDER = [g[0] for g in GROUPS] + ["other"]


def group_of(carrier):
    for name, _, exact, regex in GROUPS:
        if carrier in exact or (regex and re.search(regex, carrier)):
            return name
    return "other"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load(run):
    folder = Path("results") / run / "networks"
    files = sorted(folder.glob("solved_*.nc")) or sorted(folder.glob("*.nc"))
    if not files:
        raise FileNotFoundError(f"No solved network in {folder} - check the run name.")
    print(f"Loading {run}")
    return pypsa.Network(files[-1])


def local(df):
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC").tz_convert(TIMEZONE).tz_localize(None)
    return df


def table(n, comp):
    return getattr(n, comp, pd.DataFrame())


def series(n, comp, attr):
    dyn = getattr(n, f"{comp}_t", None)
    df = getattr(dyn, attr, None) if dyn is not None else None
    return df if df is not None else pd.DataFrame(index=n.snapshots)


def by_carrier(p, carriers):
    """Sum columns of p (MW, one column per component) per carrier."""
    p = p[[c for c in carriers.index if c in p.columns]]
    return p.T.groupby(carriers[p.columns].values).sum().T


def balance_by_carrier(n):
    """MW into (+) and out of (-) all electricity buses, one column per carrier."""
    # + own grid connection buses of fleets (variant B), so their losses show as grid losses
    is_elec = n.buses.carrier.isin(ELEC_BUS_CARRIERS) | n.buses.carrier.str.endswith("grid connection")
    elec = set(n.buses.index[is_elec])
    parts = []

    # one-port components: generators, storage units, stores (+ = into the bus), loads (- )
    for comp, sign in [("generators", 1), ("storage_units", 1), ("stores", 1), ("loads", -1)]:
        df = table(n, comp)
        if df.empty or "bus" not in df.columns:
            continue
        sel = df[df.bus.isin(elec)]
        parts.append(sign * by_carrier(series(n, comp, "p"), sel.carrier))

    # branches: power that LEAVES a bus at port i is p_i, so the bus gains -p_i
    for comp in ["links", "lines"]:
        df = table(n, comp)
        if df.empty:
            continue
        carriers = df.carrier if comp == "links" else pd.Series("AC", index=df.index)
        for i in range(10):
            if f"bus{i}" not in df.columns:
                break
            sel = df.index[df[f"bus{i}"].isin(elec)]
            if len(sel):
                parts.append(-by_carrier(series(n, comp, f"p{i}"), carriers[sel]))

    out = pd.concat(parts, axis=1).fillna(0.0)
    return out.T.groupby(level=0).sum().T


def balance_by_group(n):
    by_c = balance_by_carrier(n)
    # VIPV is not on an electricity bus: add it as supply and as part of its fleet's charging
    gens = table(n, "generators")
    gp = series(n, "generators", "p")
    for fleet, (charger, vipv) in FLEETS.items():
        idx = gens.index[gens.carrier == vipv]
        if len(idx):
            v = gp[[i for i in idx if i in gp.columns]].sum(axis=1)
            by_c[vipv] = v
            by_c[f"{fleet} VIPV use"] = -v
    groups = {c: group_of(c) for c in by_c.columns}
    groups.update({f"{f} VIPV use": f"{f} charging" for f in FLEETS})
    bal = by_c.T.groupby(by_c.columns.map(groups)).sum().T
    return bal[[g for g in ORDER if g in bal.columns]]


def mean_price(n, bus_carrier="AC"):
    buses = n.buses.index[n.buses.carrier == bus_carrier]
    mp = series(n, "buses", "marginal_price")
    return mp[[b for b in buses if b in mp.columns]].mean(axis=1)


def print_other(n, label):
    """List the carriers that ended up in 'other', so they can be given a group."""
    by_c = balance_by_carrier(n)
    w = n.snapshot_weightings.generators
    other = [c for c in by_c.columns if group_of(c) == "other"]
    if other:
        twh = by_c[other].mul(w, axis=0).sum().div(1e6).round(3).sort_values()
        print(f"  {label}: carriers in 'other' [TWh, + supply / - demand]:")
        print("    " + twh.to_string().replace("\n", "\n    "))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = sys.argv[1:]
    runs = {r: r for r in args} if args else DEFAULT_RUNS
    OUT.mkdir(parents=True, exist_ok=True)

    data = {}
    for label, run in runs.items():
        n = load(run)
        bal = balance_by_group(n)
        gap = bal.sum(axis=1).abs().max()
        print(f"  {label}: largest hourly gap supply - demand = {gap:.2f} MW (should be ~0)")
        w = n.snapshot_weightings.generators
        print_other(n, label)
        prices = pd.DataFrame({"HV": mean_price(n, "AC"), "LV": mean_price(n, "low voltage")})
        data[label] = {"bal": local(bal), "price": local(prices), "w": w}

    # one colour per group, same in every plot; groups present in any run
    groups = [g for g in ORDER if any(g in d["bal"].columns for d in data.values())]

    # yearly table [TWh]: supply and demand per group
    rows = {}
    for label, d in data.items():
        e = d["bal"].mul(d["w"].values, axis=0)
        rows[(label, "supply")] = e.clip(lower=0).sum() / 1e6
        rows[(label, "demand")] = -e.clip(upper=0).sum() / 1e6
    tab = pd.DataFrame(rows).reindex(groups).fillna(0).round(2) + 0.0  # +0.0 removes "-0.00"
    tab.to_csv(OUT / "table_annual_balance.csv", sep="\t")
    with open(OUT / "table_annual_balance.txt", "w") as f:
        f.write("Yearly electricity balance, all of Denmark [TWh] (tab-separated)\n\n")
        f.write(tab.to_csv(sep="\t"))
    print("\nYearly electricity balance [TWh]\n" + tab.to_string())

    # monthly change between the first two runs (e.g. VIPV - base) [TWh, + = more supply / more demand]
    if len(data) >= 2:
        (l1, d1), (l2, d2) = list(data.items())[:2]
        monthly = {}
        for label, d in [(l1, d1), (l2, d2)]:
            e = d["bal"].reindex(columns=groups, fill_value=0.0).mul(d["w"].values, axis=0)
            # flip demand groups to positive so "+" always means "more of it"
            sign = pd.Series({g: -1.0 if (e[g].sum() < 0) else 1.0 for g in groups})
            monthly[label] = (e * sign).groupby(e.index.month).sum() / 1e6
        diff = (monthly[l2] - monthly[l1]).T.round(3) + 0.0
        diff.columns = list("JFMAMJJASOND")[: diff.shape[1]]
        diff["year"] = diff.sum(axis=1).round(3)
        diff = diff[diff["year"].abs() > 0.001]
        with open(OUT / "table_monthly_difference.txt", "w") as f:
            f.write(f"Monthly change {l2} minus {l1} [TWh], + = more of it (more supply or more demand)\n\n")
            f.write(diff.to_csv(sep="\t"))
        print(f"\nMonthly change {l2} - {l1} [TWh] (+ = more of it)\n" + diff.to_string())

    # plots
    for period, (start, end) in PERIODS.items():
        last = pd.Timestamp(end) - pd.Timedelta("1min")  # end date itself is excluded
        nrow = len(data) + 1
        fig, axes = plt.subplots(nrow, 1, figsize=(14, 3.6 * len(data) + 2.4), sharex=True,
                                 gridspec_kw={"height_ratios": [3] * len(data) + [1.3]})
        ymax = 0
        for ax, (label, d) in zip(axes, data.items()):
            b = d["bal"].loc[start:last].reindex(columns=groups, fill_value=0.0) / 1e3  # GW
            pos, neg = b.clip(lower=0), b.clip(upper=0)
            ax.stackplot(b.index, pos.T.values, colors=[COLORS[g] for g in groups], linewidth=0)
            ax.stackplot(b.index, neg.T.values, colors=[COLORS[g] for g in groups], linewidth=0)
            ax.axhline(0, color="black", lw=0.6)
            ax.set_ylabel("GW")
            ax.set_title(f"{label}: electricity supply (+) and demand (-)", loc="left", fontsize=11)
            ymax = max(ymax, pos.sum(axis=1).max(), -neg.sum(axis=1).min())
        for ax in axes[:-1]:
            ax.set_ylim(-ymax * 1.05, ymax * 1.05)
        for k, (label, d) in enumerate(data.items()):
            pr = d["price"].loc[start:last]
            axes[-1].plot(pr["HV"], lw=1, color=f"C{k}", label=f"{label}, high voltage")
            axes[-1].plot(pr["LV"], lw=1, ls="--", color=f"C{k}", label=f"{label}, low voltage")
        axes[-1].set_ylabel("EUR/MWh")
        axes[-1].set_title("Mean electricity price: high voltage (solid) and low voltage (dashed)", loc="left", fontsize=11)
        axes[-1].legend(loc="upper right", fontsize=8)
        handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[g]) for g in groups]
        fig.legend(handles, groups, loc="center left", bbox_to_anchor=(1.0, 0.55), fontsize=9, frameon=False)
        fig.suptitle(f"Denmark electricity balance, {period.replace('_', ' ')} ({start} to {last:%Y-%m-%d})", fontsize=13)
        fig.tight_layout()
        fig.savefig(OUT / f"balance_{period}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {OUT / f'balance_{period}.png'}")


if __name__ == "__main__":
    main()