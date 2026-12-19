"""Quick checks: distribution grid cost and PV at its cap.
Run with: pixi run python analysis/quick_checks.py"""
from pathlib import Path
import pypsa

RUNS = ["dk-2050-base", "dk-2050-vipv"]

for run in RUNS:
    file = sorted((Path("results") / run / "networks").glob("*.nc"))[-1]
    n = pypsa.Network(file)
    print(f"\n===== {run} =====")

    # 1) Distribution grid: capacity and yearly cost
    dg = n.links[(n.links.carrier == "electricity distribution grid")
                 & ~n.links.index.str.endswith("-reversed")]
    cost = (dg.p_nom_opt * dg.capital_cost).sum() / 1e6
    print(f"Distribution grid: {dg.p_nom_opt.sum() / 1e3:.2f} GW, {cost:.0f} M EUR/yr "
          f"= {100 * cost * 1e6 / n.objective:.1f} % of total system cost")

    # 2) PV: built capacity vs allowed maximum (equal = at the cap)
    pv = n.generators[n.generators.carrier.isin(["solar", "solar-hsat", "solar rooftop"])]
    table = pv.groupby("carrier")[["p_nom_opt", "p_nom_max"]].sum() / 1e3
    table["used [%]"] = 100 * table.p_nom_opt / table.p_nom_max
    print("PV [GW]:")
    print(table.round(2))