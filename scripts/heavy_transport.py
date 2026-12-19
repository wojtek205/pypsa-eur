"""
Separate road fleets: vans, buses and trucks (in addition to PyPSA-Eur's passenger cars).

Save this file as:  pypsa-eur/scripts/heavy_transport.py   (replaces the old version)

WHAT IT DOES
------------
PyPSA-Eur puts ALL road transport energy (cars, vans, buses, trucks, ...) on the
passenger-car EV battery. This function moves the van, bus and truck shares to their own fleets:

    GRID --car charger--> [car EV battery]   --> cars driving        (V2G, car profiles)
         --van charger--> [van EV battery]   --> vans driving        (V2G, car profiles)
         --bus charger--> [bus EV battery]   --> buses driving       (no V2G, depot charging)
       --truck charger--> [truck EV battery] --> trucks driving      (no V2G, depot charging)

For each node and each fleet in the config:
  1. demand share   = fleet energy / (total road + non-electric rail)   [JRC-IDEES, per node]
  2. the car "land transport EV" demand is reduced by these shares (total demand unchanged)
  3. a new bus, charger, battery store and demand are added (+ V2G link if v2g: true)
  4. electric vehicles = national number of vehicles x electric share x node weight

DRIVING PROFILES PER FLEET (new)
--------------------------------
PyPSA-Eur shapes ALL road demand with one weekly traffic profile of all motor vehicles
("kfz", BASt Germany). With `traffic_profile:` set, each fleet gets its own BASt profile
(pkw = cars, lfw = vans, bus = buses, lkw = trucks; files from PyPSA-Eur PR #2278):

    fleet demand(t) = car demand(t) x share x [fleet profile(t) / kfz profile(t)]

then rescaled so the fleet's energy over the modelled period is unchanged. Dividing by
the kfz profile keeps PyPSA-Eur's temperature correction and only swaps the hourly shape.

Charging types (config: charging):
  "car"     -> same plug-in availability and morning SoC rule as PyPSA-Eur's cars (vans)
  "depot"   -> plugged in mostly at night (depot_hours)
  "traffic" -> plugged-in share follows the fleet's own traffic profile, as in PR #2278:
               avail = avail_max - (avail_max - avail_mean) x (traffic - min) / (mean - min)

Grid connection (config: connection), see connection_bus():
  "lv" (A, default) | "dedicated" (B, own costed + lossy connection) | "hv" (C, high voltage)

Config (sector: heavy_transport:), see config.dk-hd-base-2030-jun.yaml
"""

import logging

import pandas as pd

from scripts._helpers import generate_periodic_profiles, get

logger = logging.getLogger(__name__)

# JRC-IDEES columns in pop_weighted_energy_totals.csv (TWh/a per node)
DEMAND_COLUMNS = {
    "van": "total light duty road freight",  # light goods vehicles <= 3.5 t
    "bus": "total other road passenger",  # buses and coaches
    "truck": "total heavy duty road freight",  # heavy goods vehicles > 3.5 t
}


def depot_availability(snapshots, hours, avail_depot, avail_road, timezone):
    """Share of the fleet plugged in: high during depot hours (local time), low otherwise."""
    local_hour = (
        pd.DatetimeIndex(snapshots).tz_localize("UTC").tz_convert(timezone).hour
    )
    start, end = hours
    if start > end:  # e.g. 19 -> 6 (over midnight)
        at_depot = (local_hour >= start) | (local_hour < end)
    else:
        at_depot = (local_hour >= start) & (local_hour < end)
    return pd.Series(
        [avail_depot if d else avail_road for d in at_depot], index=snapshots
    )


def read_traffic(folder, name):
    """Weekly BASt traffic count (168 hourly values, Monday 00:00 first), mean = 1."""
    counts = pd.read_csv(
        f"{folder}/{name}.csv", skiprows=2, usecols=["count"]
    ).squeeze("columns")
    if len(counts) != 168:
        raise ValueError(f"{folder}/{name}.csv has {len(counts)} rows, expected 168.")
    return counts / counts.mean()


def weekly_to_snapshots(weekly, snapshots, node):
    """Repeat a 168-hour weekly profile over the snapshots (local time + summer time of the node)."""
    index = pd.DatetimeIndex(snapshots)
    if index.tz is None:
        index = index.tz_localize("UTC")
    profile = generate_periodic_profiles(index, [node], weekly.values)
    return pd.Series(profile[node].astype(float).values, index=snapshots)


def traffic_availability(traffic, avail_max, avail_mean):
    """Plugged-in share: highest when traffic is lowest (formula from PyPSA-Eur)."""
    avail = avail_max - (avail_max - avail_mean) * (traffic - traffic.min()) / (
        traffic.mean() - traffic.min()
    )
    return avail.clip(lower=0.0)


def reshape(demand, ratio, weights):
    """Swap the hourly shape of a demand series, keeping its energy in the modelled period."""
    new = demand * ratio
    return new * (demand.mul(weights).sum() / new.mul(weights).sum())


def connection_bus(n, fleet, fcfg, node, lv_bus, v2g_p_nom):
    """Where the fleet's chargers (and V2G) connect to the grid - config `connection:`

      "lv"        (variant A, default) low-voltage bus, shares the distribution grid with
                  households, heat pumps and cars; no extra cost
      "dedicated" (variant B) own grid connection from the high-voltage bus, sized by the
                  model for this fleet alone, with its own cost and losses (default: same
                  cost per MW and efficiency as the distribution grid)
      "hv"        (variant C) directly on the high-voltage bus: no distribution grid,
                  no cost, no losses (large depots / charging hubs on their own substation)
    """
    connection = fcfg.get("connection", "lv")
    if connection == "lv":
        return lv_bus
    hv_bus = n.buses.at[lv_bus, "location"]  # the node's high-voltage (AC) bus
    if connection == "hv":
        return hv_bus
    if connection != "dedicated":
        raise ValueError(f"{fleet}: connection must be 'lv', 'dedicated' or 'hv', not {connection!r}")

    dist = n.links[
        (n.links.carrier == "electricity distribution grid")
        & (n.links.bus0 == hv_bus)
        & ~n.links.index.str.endswith("-reversed")
    ]
    ref = dist.iloc[0] if len(dist) else None
    capital_cost = fcfg.get("connection_capital_cost", ref.capital_cost if ref is not None else 0.0)
    efficiency = fcfg.get("connection_efficiency", ref.efficiency if ref is not None else 1.0)
    lifetime = ref.lifetime if ref is not None else 40.0

    carrier = f"{fleet} grid connection"
    if carrier not in n.carriers.index:
        n.add("Carrier", carrier)
    bus = f"{hv_bus} {carrier}"
    n.add("Bus", bus, location=hv_bus, carrier=carrier, unit="MWh_el")
    n.add(
        "Link",
        bus,
        bus0=hv_bus,
        bus1=bus,
        carrier=carrier,
        p_nom_extendable=True,  # sized by the model = the fleet's own peak
        capital_cost=capital_cost,
        efficiency=efficiency,
        lifetime=lifetime,
    )
    if v2g_p_nom:  # way back for V2G, same losses, no extra cost (cable already paid)
        n.add(
            "Link",
            f"{bus}-reversed",
            bus0=bus,
            bus1=hv_bus,
            carrier=carrier,
            p_nom=v2g_p_nom,
            efficiency=efficiency,
        )
    if "reversed" in n.links.columns:  # keep solve_network's bidirectional-link check happy
        n.links.loc[n.links.carrier == carrier, "reversed"] = False
    logger.info(
        f"{fleet} at {hv_bus}: own grid connection, {capital_cost:,.0f} EUR/MW/yr, "
        f"efficiency {efficiency:.3f}"
    )
    return bus


def add_heavy_transport(n, inputs, sector_options, current_horizon):
    cfg = sector_options.get("heavy_transport", {}) or {}
    if not cfg.get("enable", False):
        logger.info("Heavy transport disabled - all road transport stays in the car demand.")
        return

    electric_share = get(sector_options["land_transport_electric_share"], current_horizon)
    if electric_share <= 0:
        logger.info("Electric share is 0 - no electric fleets added.")
        return

    car_loads = n.loads.index[n.loads.carrier == "land transport EV"]
    car_chargers = n.links[n.links.carrier == "BEV charger"]
    car_stores = n.stores[n.stores.carrier == "EV battery"]
    if car_loads.empty or car_chargers.empty:
        logger.warning("No car EV components found - fleets not added.")
        return

    # --- demand shares per node (from JRC-IDEES, already prepared by PyPSA-Eur) ---
    energy = pd.read_csv(inputs["pop_weighted_energy_totals"], index_col=0)
    base = energy["total road"] + energy["total rail"] - energy["electricity rail"]

    # node -> names of the car components at that node
    location = n.buses.location
    car_load_at = pd.Series(car_loads, index=n.loads.loc[car_loads, "bus"].map(location))
    charger_at = pd.Series(car_chargers.index, index=location[car_chargers.bus1].values)
    store_at = pd.Series(car_stores.index, index=location[car_stores.bus].values)
    node_weight = car_chargers.p_nom.groupby(location[car_chargers.bus1].values).sum()
    node_weight = node_weight / node_weight.sum()

    # car time series, reused for fleets with charging: "car"
    car_avail = n.get_switchable_as_dense("Link", "p_max_pu")[car_chargers.index]
    car_min_soc = n.get_switchable_as_dense("Store", "e_min_pu")[car_stores.index]

    # traffic profiles per vehicle type (optional)
    folder = cfg.get("profiles_folder", "data/mobility_profiles_interim")
    uses_profiles = cfg.get("car_traffic_profile") or any(
        isinstance(cfg.get(f), dict) and cfg[f].get("traffic_profile")
        for f in DEMAND_COLUMNS
    )
    kfz = read_traffic(folder, "kfz") if uses_profiles else None
    weights = n.snapshot_weightings.generators

    if len({loc[:2] for loc in node_weight.index}) > 1:
        logger.warning(
            "More than one country: national vehicle numbers in the config are "
            "distributed over ALL nodes. Only correct for single-country models."
        )

    total_share = pd.Series(0.0, index=node_weight.index)

    for fleet, column in DEMAND_COLUMNS.items():
        if fleet not in cfg:
            continue  # fleet not in config -> stays in the car demand
        fcfg = cfg[fleet]
        share = (energy[column] / base).reindex(node_weight.index).fillna(0.0)
        if share.sum() == 0:
            raise ValueError(
                f"No {fleet} demand found for nodes {list(node_weight.index)} in "
                f"pop_weighted_energy_totals.csv - check that node names match."
            )
        total_share += share

        n_vehicles = fcfg["number_vehicles"] * electric_share * node_weight
        charging = fcfg.get("charging", "depot")
        flex_share = fcfg.get("dsm_availability", 1.0)  # share of fleet with smart charging/V2G
        profile_name = fcfg.get("traffic_profile")
        traffic = read_traffic(folder, profile_name) if profile_name else None

        if charging == "depot":
            depot = depot_availability(
                n.snapshots,
                fcfg.get("depot_hours", [19, 6]),
                fcfg.get("availability_depot", 0.9),
                fcfg.get("availability_road", 0.2),
                cfg.get("timezone", "Europe/Copenhagen"),
            )
        elif charging == "traffic":
            if traffic is None:
                raise ValueError(f"{fleet}: charging 'traffic' needs a traffic_profile.")
            weekly_avail = traffic_availability(
                traffic, fcfg["avail_max"], fcfg["avail_mean"]
            )

        carriers = {
            "bus": f"{fleet} EV battery",
            "charger": f"{fleet} charger",
            "load": f"land transport {fleet} EV",
            "v2g": f"{fleet} V2G",
        }
        for c in carriers.values():
            if c not in n.carriers.index:
                n.add("Carrier", c)

        for node in node_weight.index:
            car_load = car_load_at[node]
            fleet_demand = n.loads_t.p_set[car_load] * share[node]  # MW, kfz shape
            if traffic is not None:  # swap to the fleet's own driving profile
                ratio = weekly_to_snapshots(traffic / kfz, n.snapshots, node)
                fleet_demand = reshape(fleet_demand, ratio, weights)
            ev_bus = f"{node} {fleet} EV battery"
            p_charger = n_vehicles[node] * fcfg["charger_kw"] / 1e3  # kW -> MW
            v2g_p_nom = p_charger * flex_share if fcfg.get("v2g", False) else 0.0
            grid_bus = connection_bus(
                n, fleet, fcfg, node, car_chargers.at[charger_at[node], "bus0"], v2g_p_nom
            )

            if charging == "car":  # same plug-in profile and morning SoC rule as cars
                avail = car_avail[charger_at[node]]
                min_soc = car_min_soc[store_at[node]] if node in store_at.index else 0.0
            elif charging == "traffic":  # plugged in when the fleet is not driving
                avail = weekly_to_snapshots(weekly_avail, n.snapshots, node)
                min_soc = fcfg.get("min_soc", 0.0)
            else:  # depot charging
                avail = depot
                min_soc = fcfg.get("min_soc", 0.0)

            n.add("Bus", ev_bus, location=node, carrier=carriers["bus"], unit="MWh_el")
            n.add(
                "Load",
                f"{node} land transport {fleet} EV",
                bus=ev_bus,
                carrier=carriers["load"],
                p_set=fleet_demand,
            )
            n.add(
                "Link",
                f"{node} {fleet} charger",
                bus0=grid_bus,  # LV (A), own connection (B) or HV (C)
                bus1=ev_bus,
                carrier=carriers["charger"],
                p_nom=p_charger,
                p_max_pu=avail,
                efficiency=sector_options["bev_charge_efficiency"],
                lifetime=1,
            )
            n.add(
                "Store",
                f"{node} {fleet} EV battery",
                bus=ev_bus,
                carrier=carriers["bus"],
                e_nom=n_vehicles[node] * fcfg["battery_kwh"] / 1e3 * flex_share,  # kWh -> MWh
                e_cyclic=True,
                e_min_pu=min_soc,
            )
            if fcfg.get("v2g", False):  # same set-up as PyPSA-Eur's car V2G
                n.add(
                    "Link",
                    f"{node} {fleet} V2G",
                    bus0=ev_bus,
                    bus1=grid_bus,
                    carrier=carriers["v2g"],
                    p_nom=v2g_p_nom,
                    p_max_pu=avail,
                    efficiency=sector_options["bev_charge_efficiency"],
                    lifetime=1,
                )

        energy_period = (
            n.loads_t.p_set[[f"{nd} land transport {fleet} EV" for nd in node_weight.index]]
            .mul(weights, axis=0)
            .sum()
            .sum()
        )
        logger.info(
            f"Fleet {fleet}: {n_vehicles.sum():,.0f} EVs, "
            f"{100 * share.mean():.1f}% of land transport demand, "
            f"profile={profile_name or 'kfz (as cars)'}, "
            f"charging={charging}, V2G={fcfg.get('v2g', False)}, "
            f"connection={fcfg.get('connection', 'lv')}, "
            f"{n_vehicles.sum() * fcfg['charger_kw'] / 1e3:,.0f} MW chargers, "
            f"{n_vehicles.sum() * fcfg['battery_kwh'] / 1e3 * flex_share:,.0f} MWh batteries, "
            f"{energy_period / 1e3:,.1f} GWh demand in modelled period"
        )

    # --- remove the moved shares from the car demand (total stays the same) ---
    car_profile = cfg.get("car_traffic_profile")
    car_traffic = read_traffic(folder, car_profile) if car_profile else None
    for node in node_weight.index:
        car = n.loads_t.p_set[car_load_at[node]] * (1 - total_share[node])
        if car_traffic is not None:  # cars only: pkw profile instead of all vehicles
            ratio = weekly_to_snapshots(car_traffic / kfz, n.snapshots, node)
            car = reshape(car, ratio, weights)
        n.loads_t.p_set[car_load_at[node]] = car
    logger.info(
        f"Car EV demand reduced by {100 * total_share.mean():.1f}% (moved to other fleets), "
        f"profile={car_profile or 'kfz'}"
    )