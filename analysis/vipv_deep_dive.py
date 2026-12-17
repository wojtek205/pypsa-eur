"""
VIPV deep dive: the analyses asked for in the December supervision meetings,
plus a 2030 vs 2050 comparison of the VIPV effect.

Save as:  pypsa-eur/analysis/vipv_deep_dive.py
Run with: pixi run python analysis/vipv_deep_dive.py

Needs the four solved runs below in results/<run>/networks/.
Output:   results/vipv_deep_dive/   (PNG plots + tables as CSV and tab-separated TXT)

  A  2030 vs 2050: key VIPV metrics side by side                 (table A, plot A)
  B  Note 2: what VIPV replaces - PV, wind, storage capacities    (table B, plot B)
  C  Note 3: why the distribution grid peak does not drop        (table C, plots C1-C2)
  D  Note 4: winter + summer weeks - charging vs price, wind,
             solar and heat demand                                (plots D1-D4)
  E  Note 5: vans and V2G - duration curves and time shares      (table E, plots E1-E2)
All times in Danish local time. Energies use snapshot weightings.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
RUNS = {  # year -> (base run, VIPV run)
    "2030": ("dk-hd-traffic-2030-fy", "dk-hd-traffic-vipv-2030-fy-d075-e100"),
    "2050": ("dk-2050-base", "dk-2050-vipv"),
}
DETAIL_YEAR = "2050"  # analyses B-E are made for this year (A always compares both)
WINTER_WEEKS = "2013-01-07"  # Monday; two weeks are shown
SUMMER_WEEKS = "2013-06-03"
TIMEZONE = "Europe/Copenhagen"
PEAK_HOURS = 100  # number of highest distribution-grid hours analysed in C

OUT = Path("results") / "vipv_deep_dive"
OUT.mkdir(parents=True, exist_ok=True)

FLEETS = {
    "car": {"charger": "BEV charger", "store": "EV battery", "load": "land transport EV", "v2g": "V2G", "vipv": "VIPV"},
    "van": {"charger": "van charger", "store": "van EV battery", "load": "land transport van EV", "v2g": "van V2G", "vipv": "VIPV van"},
    "bus": {"charger": "bus charger", "store": "bus EV battery", "load": "land transport bus EV", "v2g": None, "vipv": "VIPV bus"},
    "truck": {"charger": "truck charger", "store": "truck EV battery", "load": "land transport truck EV", "v2g": None, "vipv": "VIPV truck"},
}
FLEET_COLORS = {"car": "tab:blue", "van": "tab:cyan", "bus": "tab:green", "truck": "tab:purple"}
VIPV_CARRIERS = [c["vipv"] for c in FLEETS.values()]
WIND = ["onwind", "offwind-ac", "offwind-dc", "offwind-float"]
SOLAR = ["solar", "solar-hsat", "solar rooftop"]
# capacities worth comparing in B (free "stores" of fuels are left out: their size is arbitrary)
CAPACITY_ITEMS = {
    "Utility PV (fixed) [GW]": ("Generator", ["solar"]),
    "Utility PV (tracking) [GW]": ("Generator", ["solar-hsat"]),
    "Rooftop PV [GW]": ("Generator", ["solar rooftop"]),
    "Onshore wind [GW]": ("Generator", ["onwind"]),
    "Offshore wind [GW]": ("Generator", ["offwind-ac", "offwind-dc", "offwind-float"]),
    "Utility battery [GWh]": ("Store", ["battery"]),
    "Home battery [GWh]": ("Store", ["home battery"]),
    "Electrolysis [GW]": ("Link", ["H2 Electrolysis"]),
    "H2 storage [GWh]": ("Store", ["H2 Store", "H2"]),
    "Distribution grid [GW]": ("Link", ["electricity distribution grid"]),
    "Gas turbines OCGT/CCGT [GW]": ("Link", ["OCGT", "CCGT"]),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)
    print(f"  saved: {OUT / name}.png")


def save_table(df, name, title):
    df.to_csv(OUT / f"{name}.csv")
    df.round(2).to_csv(OUT / f"{name}.txt", sep="\t")  # paste into Excel
    print(f"\n=== {title} ===")
    print(df.round(2).to_string())


def local(obj):
    obj = obj.copy()
    obj.index = pd.DatetimeIndex(obj.index).tz_localize("UTC").tz_convert(TIMEZONE).tz_localize(None)
    return obj


def cols(df, index):
    return [c for c in index if c in df.columns]


def grid_flow(n):
    """Net HV -> LV flow and real capacity of the distribution grid.
    PyPSA-Eur splits this bidirectional, lossy link into a forward link and a '-reversed'
    copy with the same capacity, so capacity must be counted once and flows netted."""
    dist = n.links.index[n.links.carrier == "electricity distribution grid"]
    fwd = dist[~dist.str.endswith("-reversed")]
    rev = dist[dist.str.endswith("-reversed")]
    flow = n.links_t.p0[cols(n.links_t.p0, fwd)].sum(axis=1) - n.links_t.p0[cols(n.links_t.p0, rev)].sum(axis=1)
    return flow, n.links.loc[fwd, "p_nom_opt"].sum()


def electricity_use(n, links):
    """Electricity drawn by links (MW), read at whichever port connects to an electricity bus."""
    elec_buses = n.buses.index[n.buses.carrier.isin(["AC", "low voltage"])]
    total = pd.Series(0.0, index=n.snapshots)
    for i in range(5):
        bus_col, p_name = f"bus{i}", f"p{i}"
        if bus_col not in n.links.columns or not hasattr(n.links_t, p_name):
            continue
        port = links[n.links.loc[links, bus_col].isin(elec_buses)]
        p = getattr(n.links_t, p_name)
        total += p[cols(p, port)].sum(axis=1)
    return total


def load(run):
    folder = Path("results") / run / "networks"
    files = sorted(folder.glob("solved_*.nc")) or sorted(folder.glob("*.nc"))
    if not files:
        raise FileNotFoundError(f"No solved network in {folder} - check the run name.")
    print(f"Loading {run}")
    return pypsa.Network(files[-1])


def extract(n):
    """Everything this script needs from one solved network (MW time series, local time)."""
    w = n.snapshot_weightings.generators
    r = {"w": local(w), "fleets": {}}
    gen_avail = n.get_switchable_as_dense("Generator", "p_max_pu")
    link_avail = n.get_switchable_as_dense("Link", "p_max_pu")
    zero = pd.Series(0.0, index=n.snapshots)

    for fleet, c in FLEETS.items():
        chargers = n.links.index[n.links.carrier == c["charger"]]
        if chargers.empty:
            continue
        stores = n.stores.index[n.stores.carrier == c["store"]]
        loads = n.loads.index[n.loads.carrier == c["load"]]
        v2g = n.links.index[n.links.carrier == c["v2g"]] if c["v2g"] else []
        vipv = n.generators.index[n.generators.carrier == c["vipv"]]
        e_nom = n.stores.loc[stores, "e_nom_opt"].sum()
        df = pd.DataFrame({
            "charging": n.links_t.p0[cols(n.links_t.p0, chargers)].sum(axis=1),
            # charging power the fleet could draw in this hour (plugged-in share x charger power)
            "charge_limit": link_avail[chargers].mul(n.links.loc[chargers, "p_nom_opt"]).sum(axis=1),
            "v2g": -n.links_t.p1[cols(n.links_t.p1, v2g)].sum(axis=1) if len(v2g) else zero,
            "driving": n.loads_t.p[cols(n.loads_t.p, loads)].sum(axis=1),
            "vipv_used": n.generators_t.p[cols(n.generators_t.p, vipv)].sum(axis=1) if len(vipv) else zero,
            "vipv_avail": gen_avail[vipv].mul(n.generators.loc[vipv, "p_nom_opt"]).sum(axis=1) if len(vipv) else zero,
            "soc": n.stores_t.e[cols(n.stores_t.e, stores)].sum(axis=1) / e_nom * 100 if e_nom > 0 else zero,
        })
        df.attrs["charger_mw"] = n.links.loc[chargers, "p_nom_opt"].sum()
        df.attrs["battery_mwh"] = e_nom
        df.attrs["vipv_mw"] = n.generators.loc[vipv, "p_nom_opt"].sum() if len(vipv) else 0.0
        r["fleets"][fleet] = local(df)

    ac = n.buses.index[n.buses.carrier == "AC"]
    r["price"] = local(n.buses_t.marginal_price[ac].mean(axis=1))
    r["cost"] = n.objective / 1e6

    gp = n.generators_t.p
    by_carrier = gp.T.groupby(n.generators.carrier).sum().T
    r["wind"] = local(by_carrier.reindex(columns=WIND, fill_value=0).sum(axis=1))
    r["solar"] = local(by_carrier.reindex(columns=SOLAR, fill_value=0).sum(axis=1))
    heat = n.loads.index[n.loads.carrier.str.contains("heat")]
    r["heat"] = local(n.loads_t.p[cols(n.loads_t.p, heat)].sum(axis=1))
    lv_loads = n.loads.index[n.loads.carrier == "electricity"]
    r["elec_load"] = local(n.loads_t.p[cols(n.loads_t.p, lv_loads)].sum(axis=1))
    hp = n.links.index[n.links.carrier.str.contains("heat pump|resistive heater")]
    r["heat_elec"] = local(electricity_use(n, hp))

    flow, cap = grid_flow(n)
    r["dist_flow"] = local(flow)
    r["dist_cap"] = cap

    cap = {}
    for label, (comp, carriers) in CAPACITY_ITEMS.items():
        df = n.generators if comp == "Generator" else n.links if comp == "Link" else n.stores
        col = "e_nom_opt" if comp == "Store" else "p_nom_opt"
        sel = df.loc[df.carrier.isin(carriers) & ~df.index.str.endswith("-reversed"), col]
        cap[label] = sel.sum() / 1e3
    r["capacity"] = pd.Series(cap)
    r["generation"] = gp.mul(w, axis=0).sum().groupby(n.generators.carrier).sum() / 1e3  # GWh
    return r


def total(r, key):
    return sum(f[key] for f in r["fleets"].values())


def energy(series, r):
    return (series * r["w"]).sum() / 1e3  # GWh


# ---------------------------------------------------------------------------
# Load all runs
# ---------------------------------------------------------------------------
res = {}
for year, (base, vipv) in RUNS.items():
    res[year] = {"base": extract(load(base)), "vipv": extract(load(vipv))}

# ---------------------------------------------------------------------------
# A - 2030 vs 2050: key VIPV metrics
# ---------------------------------------------------------------------------
rows = {}
for year, d in res.items():
    b, v = d["base"], d["vipv"]
    vipv_mw = sum(f.attrs["vipv_mw"] for f in v["fleets"].values())
    used = energy(total(v, "vipv_used"), v)
    avail = energy(total(v, "vipv_avail"), v)
    saving = b["cost"] - v["cost"]
    rows[year] = {
        "EVs electric share": "20 %" if year == "2030" else "100 %",
        "VIPV capacity [MW]": vipv_mw,
        "VIPV used [GWh]": used,
        "VIPV utilisation [%]": 100 * used / avail if avail else np.nan,
        "Driving covered by VIPV [%]": 100 * used / energy(total(v, "driving"), v),
        "Grid charging, base [GWh]": energy(total(b, "charging"), b),
        "Change in grid charging [GWh]": energy(total(v, "charging"), v) - energy(total(b, "charging"), b),
        "Change in V2G [GWh]": energy(total(v, "v2g"), v) - energy(total(b, "v2g"), b),
        "System cost, base [M EUR/yr]": b["cost"],
        "System cost saving [M EUR/yr]": saving,
        "System cost saving [%]": 100 * saving / b["cost"],
        "Saving per kW VIPV [EUR/kW/yr]": 1e3 * saving / vipv_mw if vipv_mw else np.nan,
        "Value per MWh VIPV used [EUR/MWh]": 1e3 * saving / used if used else np.nan,
        "Rooftop PV change [MW]": 1e3 * (v["capacity"]["Rooftop PV [GW]"] - b["capacity"]["Rooftop PV [GW]"]),
        "Utility PV change [MW]": 1e3 * (v["capacity"][["Utility PV (fixed) [GW]", "Utility PV (tracking) [GW]"]].sum()
                                         - b["capacity"][["Utility PV (fixed) [GW]", "Utility PV (tracking) [GW]"]].sum()),
        "Wind change [MW]": 1e3 * (v["capacity"][["Onshore wind [GW]", "Offshore wind [GW]"]].sum()
                                   - b["capacity"][["Onshore wind [GW]", "Offshore wind [GW]"]].sum()),
        "Avg. price, base [EUR/MWh]": b["price"].mean(),
        "Price change [EUR/MWh]": v["price"].mean() - b["price"].mean(),
        "Distribution grid capacity change [MW]": v["dist_cap"] - b["dist_cap"],
    }
tableA = pd.DataFrame(rows)
save_table(tableA, "A_2030_vs_2050", "A: VIPV effect, 2030 vs 2050")

fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, (key, label) in zip(axes, [
    ("VIPV used [GWh]", "VIPV used [GWh]"),
    ("System cost saving [M EUR/yr]", "Cost saving [M€/yr]"),
    ("Saving per kW VIPV [EUR/kW/yr]", "Saving per kW [€/kW/yr]"),
    ("Driving covered by VIPV [%]", "Driving covered [%]"),
]):
    vals = tableA.loc[key].astype(float)
    ax.bar(vals.index, vals.values, color=["tab:blue", "darkorange"])
    for i, val in enumerate(vals.values):
        ax.text(i, val, f"{val:,.0f}" if val > 10 else f"{val:.1f}", ha="center", va="bottom")
    ax.set_title(label)
fig.suptitle("VIPV in 2030 (20 % EVs) vs 2050 (100 % EVs, fully decarbonised)")
save(fig, "A_2030_vs_2050")

# ---------------------------------------------------------------------------
# B - Note 2: what does VIPV replace? (detail year)
# ---------------------------------------------------------------------------
b, v = res[DETAIL_YEAR]["base"], res[DETAIL_YEAR]["vipv"]
tableB = pd.DataFrame({"Base": b["capacity"], "VIPV": v["capacity"]})
tableB["Change"] = tableB["VIPV"] - tableB["Base"]
tableB["Change [%]"] = 100 * tableB["Change"] / tableB["Base"].replace(0, np.nan)
vipv_gw = sum(f.attrs["vipv_mw"] for f in v["fleets"].values()) / 1e3
tableB.loc["VIPV added [GW]"] = [0.0, vipv_gw, vipv_gw, np.nan]
gen = pd.DataFrame({"Base": b["generation"], "VIPV": v["generation"]}).fillna(0)
gen["Change"] = gen["VIPV"] - gen["Base"]
gen = gen.loc[gen.index.isin(SOLAR + WIND + VIPV_CARRIERS)]
save_table(tableB, f"B_capacities_{DETAIL_YEAR}", f"B: capacities, {DETAIL_YEAR} (GW, storage GWh)")
save_table(gen, f"B_generation_{DETAIL_YEAR}", f"B: wind and solar generation, {DETAIL_YEAR} (GWh)")

change = tableB["Change"].drop("VIPV added [GW]")
change = change[change.abs() > 1e-3].sort_values()
fig, ax = plt.subplots(figsize=(9, 0.45 * len(change) + 1.5))
ax.barh(change.index, change.values, color=["tab:red" if x < 0 else "tab:green" for x in change.values])
ax.axvline(0, color="grey", lw=0.5)
ax.set_xlabel("Change with VIPV [GW or GWh]")
ax.set_title(f"What VIPV replaces ({DETAIL_YEAR}): +{vipv_gw:.2f} GW VIPV")
save(fig, f"B_capacity_changes_{DETAIL_YEAR}")

# ---------------------------------------------------------------------------
# C - Note 3: why the distribution grid peak does not drop
# ---------------------------------------------------------------------------
peak = b["dist_flow"].nlargest(PEAK_HOURS).index  # the hours that size the grid
in_peak = lambda s: s.loc[peak].mean()  # noqa: E731
tableC = pd.DataFrame({
    "Base": {
        "Grid capacity [MW]": b["dist_cap"],
        "Highest flow [MW]": b["dist_flow"].max(),
        f"Avg. flow in base top-{PEAK_HOURS} hours [MW]": in_peak(b["dist_flow"]),
        "EV grid charging in peak hours [MW]": in_peak(total(b, "charging")),
        "V2G in peak hours [MW]": in_peak(total(b, "v2g")),
        "Heat pumps + heaters in peak hours [MW]": in_peak(b["heat_elec"]),
        "Other electricity demand in peak hours [MW]": in_peak(b["elec_load"]),
        "VIPV output in peak hours [MW]": 0.0,
    },
    "VIPV": {
        "Grid capacity [MW]": v["dist_cap"],
        "Highest flow [MW]": v["dist_flow"].max(),
        f"Avg. flow in base top-{PEAK_HOURS} hours [MW]": in_peak(v["dist_flow"]),
        "EV grid charging in peak hours [MW]": in_peak(total(v, "charging")),
        "V2G in peak hours [MW]": in_peak(total(v, "v2g")),
        "Heat pumps + heaters in peak hours [MW]": in_peak(v["heat_elec"]),
        "Other electricity demand in peak hours [MW]": in_peak(v["elec_load"]),
        "VIPV output in peak hours [MW]": in_peak(total(v, "vipv_avail")),
    },
})
tableC["Change"] = tableC["VIPV"] - tableC["Base"]
save_table(tableC, f"C_grid_peak_{DETAIL_YEAR}", f"C: distribution grid peak, {DETAIL_YEAR}")

# C1: when do the peak hours happen? (month and hour)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8))
ax1.bar(range(1, 13), pd.Series(peak.month).value_counts().reindex(range(1, 13), fill_value=0), color="tab:red")
ax1.set_xticks(range(1, 13))
ax1.set_xticklabels(list("JFMAMJJASOND"))
ax1.set_title(f"Month of the {PEAK_HOURS} highest grid hours")
ax2.bar(range(24), pd.Series(peak.hour).value_counts().reindex(range(24), fill_value=0), color="tab:red")
ax2.set_title(f"Hour of day of the {PEAK_HOURS} highest grid hours")
ax2.set_xlabel("Hour (local time)")
save(fig, f"C1_peak_hours_when_{DETAIL_YEAR}")

# C2: heatmap of grid flow (month x hour) with VIPV output on top
flow = b["dist_flow"].groupby([b["dist_flow"].index.month, b["dist_flow"].index.hour]).mean().unstack()
vipv_mh = total(v, "vipv_avail")
vipv_mh = vipv_mh.groupby([vipv_mh.index.month, vipv_mh.index.hour]).mean().unstack()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, data, title, cmap in [
    (ax1, flow / 1e3, "Distribution grid flow, base [GW]", "Reds"),
    (ax2, vipv_mh, "VIPV output [MW]", "YlOrBr"),
]:
    im = ax.imshow(data.values, aspect="auto", cmap=cmap)
    ax.set_yticks(range(12))
    ax.set_yticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day (local time)")
    ax.set_title(f"{title}, average per month and hour")
    fig.colorbar(im, ax=ax)
save(fig, f"C2_grid_vs_vipv_heatmap_{DETAIL_YEAR}")


# ---------------------------------------------------------------------------
# D - Note 4: two weeks of charging against price, wind, solar and heat demand
# ---------------------------------------------------------------------------
def weeks_plot(start, tag):
    span = slice(pd.Timestamp(start), pd.Timestamp(start) + pd.Timedelta(days=14))
    fig, axes = plt.subplots(5, 1, figsize=(15, 15), sharex=True)
    # 1 price
    axes[0].plot(b["price"].loc[span], color="tab:blue", label="base")
    axes[0].plot(v["price"].loc[span], color="darkorange", label="VIPV")
    axes[0].set_ylabel("EUR/MWh")
    axes[0].set_title("Electricity price")
    # 2 wind, solar, VIPV
    axes[1].plot(b["wind"].loc[span] / 1e3, color="tab:cyan", label="wind")
    axes[1].plot(b["solar"].loc[span] / 1e3, color="gold", label="solar (utility + rooftop)")
    axes[1].plot(total(v, "vipv_used").loc[span] / 1e3, color="darkorange", label="VIPV used")
    axes[1].set_ylabel("GW")
    axes[1].set_title("Wind and solar generation")
    # 3 heat demand + electricity for heat
    axes[2].plot(b["heat"].loc[span] / 1e3, color="tab:red", label="heat demand")
    axes[2].plot(b["heat_elec"].loc[span] / 1e3, color="darkred", ls="--", label="electricity for heat pumps/heaters")
    axes[2].set_ylabel("GW")
    axes[2].set_title("Heat demand")
    # 4 EV grid charging per fleet (VIPV run solid, base dashed)
    for fleet, color in FLEET_COLORS.items():
        if fleet in v["fleets"]:
            axes[3].plot(v["fleets"][fleet]["charging"].loc[span], color=color, label=fleet)
            axes[3].plot(b["fleets"][fleet]["charging"].loc[span], color=color, ls="--", lw=0.8)
    axes[3].set_ylabel("MW")
    axes[3].set_title("EV grid charging per fleet (solid = VIPV, dashed = base)")
    # 5 driving demand and V2G per fleet
    for fleet, color in FLEET_COLORS.items():
        if fleet in v["fleets"]:
            axes[4].plot(v["fleets"][fleet]["driving"].loc[span], color=color, label=f"{fleet} driving")
            if v["fleets"][fleet]["v2g"].abs().sum() > 0:
                axes[4].plot(-v["fleets"][fleet]["v2g"].loc[span], color=color, ls=":", label=f"{fleet} V2G (neg.)")
    axes[4].set_ylabel("MW")
    axes[4].set_title("Driving demand and V2G per fleet (VIPV run)")
    for ax in axes:
        ax.legend(fontsize=8, ncol=4, loc="upper right")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Date (Danish local time)")
    fig.suptitle(f"Two {tag} weeks ({DETAIL_YEAR}): what drives EV charging?", fontsize=13)
    save(fig, f"D_{tag}_weeks_{DETAIL_YEAR}")


weeks_plot(WINTER_WEEKS, "winter")
weeks_plot(SUMMER_WEEKS, "summer")

# D3: charging per fleet against price, as a scatter (dependency on price), winter vs summer
fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
for ax, fleet in zip(axes, FLEETS):
    if fleet not in v["fleets"]:
        continue
    f = v["fleets"][fleet]
    share = f["charging"] / f.attrs["charger_mw"] * 100
    for months, color, label in [([12, 1, 2], "tab:blue", "winter"), ([6, 7, 8], "tab:orange", "summer")]:
        m = f.index.month.isin(months)
        ax.scatter(v["price"][m], share[m], s=2, alpha=0.3, color=color, label=label)
    ax.set_title(fleet)
    ax.set_xlabel("Price [EUR/MWh]")
    ax.legend(markerscale=5, fontsize=8)
axes[0].set_ylabel("Charging [% of charger capacity]")
fig.suptitle(f"Does charging follow the price? Each dot = one hour ({DETAIL_YEAR}, VIPV run)")
save(fig, f"D3_charging_vs_price_{DETAIL_YEAR}")

# ---------------------------------------------------------------------------
# E - Note 5: vans and V2G - flexibility, duration curves and time shares
# ---------------------------------------------------------------------------
rowsE, curves = {}, {}
for run, r in [("base", b), ("VIPV", v)]:
    for fleet in ["car", "van"]:
        if fleet not in r["fleets"]:
            continue
        f = r["fleets"][fleet]
        charger, battery = f.attrs["charger_mw"], f.attrs["battery_mwh"]
        eps = 1e-3 * charger
        charging, v2g = f["charging"] > eps, f["v2g"] > eps
        rowsE[f"{fleet} ({run})"] = {
            "Charger [MW]": charger,
            "Battery (flexible) [MWh]": battery,
            "Hours to fill battery at full power [h]": battery / charger if charger else np.nan,
            "Avg. plugged-in share [%]": 100 * (f["charge_limit"] / charger).mean(),
            "Hours charging [%]": 100 * charging.mean(),
            "Hours with V2G [%]": 100 * v2g.mean(),
            "Hours plugged in but idle [%]": 100 * (~charging & ~v2g).mean(),
            "Avg. charging when charging [% of charger]": 100 * (f["charging"][charging] / charger).mean(),
            "V2G energy [GWh]": energy(f["v2g"], r),
            "Mean SoC [%]": f["soc"].mean(),
            "Hours at SoC > 95 % [%]": 100 * (f["soc"] > 95).mean(),
        }
        curves[(fleet, run)] = f
tableE = pd.DataFrame(rowsE)
save_table(tableE, f"E_car_van_flexibility_{DETAIL_YEAR}", f"E: cars vs vans, charging and V2G, {DETAIL_YEAR}")

# E1: duration curves (all hours of the year sorted from high to low)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for (fleet, run), f in curves.items():
    ls = "-" if run == "VIPV" else "--"
    color = FLEET_COLORS[fleet]
    charger = f.attrs["charger_mw"]
    axes[0].plot(np.sort(f["charging"].values / charger * 100)[::-1], color=color, ls=ls, label=f"{fleet} ({run})")
    axes[1].plot(np.sort(f["v2g"].values / charger * 100)[::-1], color=color, ls=ls, label=f"{fleet} ({run})")
    axes[2].plot(np.sort(f["soc"].values)[::-1], color=color, ls=ls, label=f"{fleet} ({run})")
for ax, title, ylabel in [
    (axes[0], "Grid charging duration curve", "% of charger capacity"),
    (axes[1], "V2G duration curve", "% of charger capacity"),
    (axes[2], "State of charge duration curve", "SoC [%]"),
]:
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Hours of the year (sorted)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
save(fig, f"E1_car_van_duration_curves_{DETAIL_YEAR}")

# E2: share of hours per state, per month (vans, VIPV run vs base)
fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
for ax, run in zip(axes, ["base", "VIPV"]):
    if ("van", run) not in curves:
        continue
    f = curves[("van", run)]
    eps = 1e-3 * f.attrs["charger_mw"]
    states = pd.DataFrame({
        "charging": f["charging"] > eps,
        "V2G": f["v2g"] > eps,
    })
    states["idle"] = ~states["charging"] & ~states["V2G"]
    monthly = states.groupby(states.index.month).mean() * 100
    monthly.plot.bar(stacked=True, ax=ax, color=["tab:cyan", "tab:red", "lightgrey"], width=0.8)
    ax.set_xticklabels(list("JFMAMJJASOND"), rotation=0)
    ax.set_title(f"Vans ({run}): share of hours per state")
    ax.set_xlabel("Month")
axes[0].set_ylabel("% of hours")
save(fig, f"E2_van_states_per_month_{DETAIL_YEAR}")

print(f"\nDone! Open: {OUT}")