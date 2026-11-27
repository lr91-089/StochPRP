# -*- coding: utf-8 -*-
# ===========================================================================
# het_prp.py
# ===========================================================================
"""
Created on Tue Feb  4 10:27:12 2025

@author: Luis Rocha

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import math
import time
import logging
import os
import sys
import argparse
from collections import deque,defaultdict
from itertools import combinations
import itertools
import networkx as nx
import threading
import random
import networkx as nx
from datetime import datetime
from math import comb


import gurobipy as gp
from gurobipy import Model, GRB, quicksum, tuplelist
from construction_procedure import generate_initial_solution




 #True, if it is always good to outsourc specific routes

gurobi_status_dict = {1: 'LOADED',
  2: 'OPTIMAL',
  3: 'INFEASIBLE',
  4: 'INF_OR_UNBD',
  5: 'UNBOUNDED',
  6: 'CUTOFF',
  7: 'ITERATION_LIMIT',
  8: 'NODE_LIMIT',
  9: 'TIME_LIMIT',
  10: 'SOLUTION_LIMIT',
  11: 'INTERRUPTED',
  12: 'NUMERIC',
  13: 'SUBOPTIMAL',
  14: 'INPROGRESS',
  15: 'USER_OBJ_LIMIT',
  16: 'WORK_LIMIT',
  17: 'MEM_LIMIT'}

# ---------------------------------------------------------------------------
# Named settings + per-instance result-path helper.
# These decide WHICH setting runs and WHERE its result CSV goes.
# ---------------------------------------------------------------------------

SETTINGS = {
    "base": {
        "recourse_gamma": 3.0,
        "fixed_own": 0,
        "fixed_crowd": 0,
        "variable_crowd_factor": 0.0,
        "r_payment": 0,
        "stoch": True,
        "MIPstart": True,
        "calc_root": False,
        "VARIABLE_COST": 0,
        "binom_dist": False,
        "binom_p": 0.05,
    },
    "sigma25": {
        "recourse_gamma": 2.5,
        "fixed_own": 0,
        "fixed_crowd": 0,
        "variable_crowd_factor": 0.0,
        "r_payment": 0,
        "stoch": True,
        "MIPstart": True,
        "calc_root": False,
        "VARIABLE_COST": 0,
        "binom_dist": False,
        "binom_p": 0.05,
    },
    "sigma2": {
        "recourse_gamma": 2.0,
        "fixed_own": 0,
        "fixed_crowd": 0,
        "variable_crowd_factor": 0.0,
        "r_payment": 0,
        "stoch": True,
        "MIPstart": True,
        "calc_root": False,
        "VARIABLE_COST": 0,
        "binom_dist": False,
        "binom_p": 0.05,
    },
    "sigma15": {
        "recourse_gamma": 1.5,
        "fixed_own": 0,
        "fixed_crowd": 0,
        "variable_crowd_factor": 0.0,
        "r_payment": 0,
        "stoch": True,
        "MIPstart": True,
        "calc_root": False,
        "VARIABLE_COST": 0,
        "binom_dist": False,
        "binom_p": 0.05,
    },
    "torres": {
        "recourse_gamma": 2.0,
        "fixed_own": 100,
        "fixed_crowd": 50,
        "variable_crowd_factor": 0.5,
        "r_payment": 0,
        "stoch": True,
        "MIPstart": True,
        "calc_root": False,
        "VARIABLE_COST": 2,   # 0 no var cost, 1 if all own vehicle, 2 if all ODs
        "binom_dist": True,
        "binom_p": 0.05,
    },
    "torres_qhalf": {
        "recourse_gamma": 2.0,
        "fixed_own": 100,
        "fixed_crowd": 50,
        "variable_crowd_factor": 0.5,
        "r_payment": 0,
        "stoch": True,
        "MIPstart": True,
        "calc_root": False,
        "VARIABLE_COST": 2,
        "binom_dist": True,
        "binom_p": 0.05,
        "q_factor": 0.5,      # crowd vehicle capacity Q2 = q_factor * Q
    },
    "torres_det": {
        "recourse_gamma": 2.0,
        "fixed_own": 100,
        "fixed_crowd": 50,
        "variable_crowd_factor": 0.5,
        "r_payment": 0,
        "stoch": False,
        "MIPstart": True,
        "calc_root": False,
        "VARIABLE_COST": 2,   # 0 no var cost, 1 if all own vehicle, 2 if all ODs
        "binom_dist": True,
        "binom_p": 0.05,
    },
    "torres_evp": {
        "recourse_gamma": 2.0,
        "fixed_own": 100,
        "fixed_crowd": 50,
        "variable_crowd_factor": 0.5,
        "r_payment": 0,
        "stoch": False,
        "MIPstart": True,
        "calc_root": False,
        "VARIABLE_COST": 2,   # 0 no var cost, 1 if all own vehicle, 2 if all ODs
        "binom_dist": True,
        "binom_p": 0.05,
        "vss": True,
    },
    "torres_evp_qhalf": {
        "recourse_gamma": 2.0,
        "fixed_own": 100,
        "fixed_crowd": 50,
        "variable_crowd_factor": 0.5,
        "r_payment": 0,
        "stoch": False,
        "MIPstart": True,
        "calc_root": False,
        "VARIABLE_COST": 2,   # 0 no var cost, 1 if all own vehicle, 2 if all ODs
        "binom_dist": True,
        "binom_p": 0.05,
        "vss": True,
        "q_factor": 0.5,      # crowd fleet capacity Q2 = q_factor * Q
    },
}


# Size of the aggregated crowd fleet in the EVP/VSS setting. Must match
# construction_procedure.EVP_CROWD_FLEET_SIZE.
EVP_CROWD_FLEET_SIZE = 5

def parse_mvprp_instance(file_path):
    data = {}
    suppliers = []
    retailers = []
    
    with open(file_path, 'r') as file:
        lines = file.readlines()
    
    # Find the start of the relevant section
    start_index = next(i for i, line in enumerate(lines) if "DIMENSION" in line)
    
    # Process relevant lines
    for line in lines[start_index:]:
        line = line.strip()
        if not line or line.startswith("COMMENT"):  # Skip empty lines and comments
            continue
        
        if "DIMENSION:" in line:
            data["num_nodes"] = int(line.split(":")[1].strip())
        elif "HORIZON:" in line:
            data["periods"] = int(line.split(":")[1].strip())
        elif "NUMBER OF VEHICLES:" in line:
            data["num_vehicles"] = int(line.split(":")[1].strip())
        elif "VEHICLE CAPACITY:" in line:
            data["Q"] = int(line.split(":")[1].strip())
        elif line.startswith("SUPPLIER"):
            continue  # Skip header
        elif line.startswith("0"):
            values = line.split()
            suppliers.append({
                "id": int(values[0]),
                "x": float(values[1]),
                "y": float(values[2]),
                "start_inv": float(values[3]),
                "inv_cost": float(values[4]),
                "var_prod_cost": float(values[5]),
                "setup_prod_cost": float(values[6]),
                "prod_capacity": float(values[7]),
                "max_inv": float(values[8])
            })
        elif line.startswith("RETAILER"):
            continue  # Skip header
        else:
            values = line.split()
            retailers.append({
                "id": int(values[0]),
                "x": float(values[1]),
                "y": float(values[2]),
                "start_inv": float(values[3]),
                "max_inv": int(values[4]),
                "min_inv": int(values[5]),
                "demand": int(values[6]),
                "inv_cost": float(values[7])
            })
    
    data["supplier"] = suppliers[0]
    data["retailers"] = retailers
    
    return data



def eliminate_subtours_components(model, edges,z, period, mipsol=True):
    #We don't care for the multiple edges, because we only check for the paths
    G = nx.DiGraph()
    for e in edges:
        G.add_edge(e[0],e[1],capacity=edges[e]["capacity"],vehicle=edges[e]["vehicle"])
    #G.add_edges_from(list(edges.keys()),edges)
    scc = [
        c
        for c in sorted(nx.strongly_connected_components(G), key=len) if len(c)>2
    ]
    for comp in scc:
        #if len(comp)>1:
            if 0 not in comp:
                comp_edges = list(combinations(comp,2))
                comp_edges += [(j,i) for i,j in comp_edges]
                subG = G.subgraph(comp)
                K = set(nx.get_edge_attributes(subG, "vehicle").values())
                if len(K)>1:
                    print("multiple vehicles in comp",K,len(comp))
                #print("st lazy cut added", len(comp))
                #glob_st_cuts.append(len(comp))
                zm = 0.0
                m = -1
                for i in list(comp):
                    if z[i]>zm:
                        m = i
                        zm = z[i]
                for k in K:
                    if mipsol==True:
                        model.cbLazy(
                            quicksum(model._x[i, j,period,k] for (i,j) in comp_edges)
                            <= quicksum(model._z[i,period,k] for i in comp)-model._z[m,period,k]
                        )
                        # Counts the cut just added (reporting only). getattr() default
                        # keeps this safe if a model was built without counters.
                        model._n_cuts_mipsol = getattr(model, "_n_cuts_mipsol", 0) + 1
                    else:
                        model.cbLazy(
                            quicksum(model._x[i, j,period,k] for (i,j) in comp_edges)
                            <= quicksum(model._z[i,period,k] for i in comp)-model._z[m,period,k]
                        )
                        # Counts the cut just added (reporting only).
                        model._n_cuts_mipnode = getattr(model, "_n_cuts_mipnode", 0) + 1
                """
                all_x_vars = model.cbGetSolution(model._x)
                epsilon = pow(10, -4)
                x_arcs = {a:all_x_vars[a] for a in all_x_vars if all_x_vars[a] > epsilon}
                all_z_vars = model.cbGetSolution(model._z)
                all_k_vars = model.cbGetSolution(model._k)
                x_edges = {(a[0],a[1]):{"capacity":x_arcs[a],"vehicle":a[3]} for a in x_arcs if a[2]==1}
                z_arcs = {(i,t):all_z_vars[(i,t)] for i in nodes for t in periods if all_z_vars[(i,t)] > epsilon}
                k_dict = {t:all_k_vars[t] for t in periods if all_k_vars[t]>epsilon}
                for e in x_arcs:
                    if e[2]==1:
                        print(e,x_arcs[e])"""
                return True
    return False

def cb(model, where):
    
    ###MIPSOL callback
    if where == GRB.Callback.MIPSOL:
        model._n_cb_mipsol = getattr(model, "_n_cb_mipsol", 0) + 1
        nodecnt = model.cbGet(GRB.Callback.MIPSOL_NODCNT)
        solcnt = model.cbGet(GRB.Callback.MIPSOL_SOLCNT)
        UB = model.cbGet(GRB.Callback.MIPSOL_OBJBST)
        LB = model.cbGet(GRB.Callback.MIPSOL_OBJBND)
        gap = (UB-LB)/UB
        all_x_vars = model.cbGetSolution(model._x)
        all_z_vars = model.cbGetSolution(model._z)
        epsilon = pow(10, -4)
        x_arcs = {a:all_x_vars[a] for a in all_x_vars if all_x_vars[a] > epsilon}
        #subtours
        for t in model._periods:
            z_vars = {a[0]:all_z_vars[a] for a in all_z_vars if (all_z_vars[a] > epsilon and a[1]==t and a[2] not in model._homok)}
            x_arcs_dict = {(a[0],a[1]):{"capacity":x_arcs[a],"vehicle":a[3]} for a in x_arcs if a[2]==t and a[3] not in model._homok and a[3]>0}
            if eliminate_subtours_components(model, x_arcs_dict,z_vars,t)==True:
                return True
    #"""
    if where == GRB.Callback.MIPNODE:
        epsilon = pow(10, -4)
        status = model.cbGet(GRB.Callback.MIPNODE_STATUS)
        if status == GRB.OPTIMAL:
            cur_lb =  model.cbGet(GRB.Callback.MIPNODE_OBJBND)
            cur_ub = model.cbGet(GRB.Callback.MIPNODE_OBJBST)
            nodecnt = model.cbGet(GRB.Callback.MIPNODE_NODCNT)
            #if nodecnt<1:
            ncut = 0
            if (nodecnt<200 or (nodecnt>200 and nodecnt - model._cb_lastnode >= 400)):
                model._cb_lastnode = nodecnt
                if model._cb_last_lower_bound<cur_lb-epsilon or model._cb_last_ub-epsilon>cur_ub:
                    model._n_cb_mipnode = getattr(model, "_n_cb_mipnode", 0) + 1
                    all_x_vars = model.cbGetNodeRel(model._x)
                    all_z_vars = model.cbGetNodeRel(model._z)
                    all_q_vars = model.cbGetNodeRel(model._q)
                    epsilon = pow(10, -4)
                    x_arcs = {a:all_x_vars[a] for a in all_x_vars if all_x_vars[a] > epsilon}
                    #if all_values_close_to_one(list(x_arcs.values()))==False:
                    for t in model._periods:
                        for k in model._vehicles:
                            if k>0:
                                x_arcs_dict = {(a[0],a[1]):{"capacity":x_arcs[a],"vehicle":a[3]} for a in x_arcs if (a[2]==t and a[3]==k)}
                                z_vars = {a[0]:all_z_vars[a] for a in all_z_vars if (all_z_vars[a] > epsilon and a[1]==t and a[2]==k)}
                                found_sec =  eliminate_subtours_components(model, x_arcs_dict,z_vars,t, mipsol=False)
                                if found_sec == True:
                                    ncut+=1
                                    if ncut>9:
                                        return True
                
                

def input_ordering_demand(df, nodes):
    # Reset index to preserve original order as a column
    df = df.reset_index().rename(columns={'index': 'original_index'})
    
    # Sort by demand (descending), then start_inv (descending), then original index (ascending)
    df = df.sort_values(['demand', 'start_inv', 'original_index'], 
                       ascending=[False, False, True])
    
    # Assign new IDs
    df["id"] = range(1, df.shape[0] + 1)
    
    # Drop the original_index column and reset index
    df = df.drop('original_index', axis=1).reset_index(drop=True)
    
    return df

def _split_route_into_trips(route, load_of, Q, max_trips=None, arc_cost=None):
    """
    SAFETY NET. With the construction using individual vehicles for every
    aggregated fleet (capacity = that fleet's per-trip capacity), every
    merged fleet route already has trips <= capacity and is returned
    unchanged. The split below only runs for older construction output or
    unforeseen cases.

    Split the Christofides route of an aggregated homogeneous fleet into
    depot trips with load <= Q (Q = the fleet's per-trip capacity), while
    keeping the Christofides tour.

    Why: the main model caps every trip of fleet k leaving the depot at one
    vehicle: f[0,j,t,k] <= cap[k]*x[0,j,t,k]. A single tour with load
    > cap[k] is therefore infeasible in the main model.

    How: the customer ORDER of the Christofides tour is kept and only cut into
    consecutive pieces (route-first / cluster-second "split", Beasley 1983).
    Cutting between a and b replaces arc (a,b) by (a,0)+(0,b); an exact DP
    picks the cuts with minimum extra cost, subject to load <= Q per trip and
    at most max_trips trips. Every Christofides arc except the cut ones is
    kept, and if the tour already fits (load <= Q) it is returned unchanged.
    Only if no consecutive split fits within max_trips does it fall back to
    first-fit-decreasing (with a warning flag).

    Returns (new_route, trip_loads, ok).
    """
    seq = [n for n in route if n != 0]
    if not seq:
        return list(route), [], True

    # If the route already consists of trips with load <= Q (the normal case,
    # since the construction uses individual vehicles per fleet, merged
    # here as consecutive trips), keep it exactly as Christofides made it.
    existing, cur = [], []
    for node in list(route)[1:]:
        if node == 0:
            if cur:
                existing.append(cur)
            cur = []
        else:
            cur.append(node)
    if cur:
        existing.append(cur)
    existing_loads = [sum(load_of(x) for x in t) for t in existing]
    if all(l <= Q + 1e-6 for l in existing_loads) and (
            max_trips is None or len(existing) <= max_trips):
        return list(route), existing_loads, True
    if arc_cost is None:
        arc_cost = lambda i, j: 0.0
    n = len(seq)
    K = max_trips if max_trips is not None else n
    INF = float("inf")

    def trip_cost(a, b):  # customers seq[a..b] inclusive as one trip
        cst = arc_cost(0, seq[a]) + arc_cost(seq[b], 0)
        for i in range(a, b):
            cst += arc_cost(seq[i], seq[i + 1])
        return cst

    # DP[j][m]: min cost to serve seq[0..j-1] with m trips
    DP = [[INF] * (K + 1) for _ in range(n + 1)]
    prev = [[None] * (K + 1) for _ in range(n + 1)]
    DP[0][0] = 0.0
    for j in range(1, n + 1):
        load = 0.0
        for a in range(j - 1, -1, -1):          # trip = seq[a..j-1]
            load += load_of(seq[a])
            if load > Q + 1e-6:
                break
            tc = trip_cost(a, j - 1)
            for m in range(1, K + 1):
                if DP[a][m - 1] + tc < DP[j][m] - 1e-9:
                    DP[j][m] = DP[a][m - 1] + tc
                    prev[j][m] = a

    best_m = min(range(1, K + 1), key=lambda m: DP[n][m])
    if DP[n][best_m] < INF:
        trips, j, m = [], n, best_m
        while j > 0:
            a = prev[j][m]
            trips.append(seq[a:j])
            j, m = a, m - 1
        trips.reverse()
        new_route = [0]
        for t in trips:
            new_route += t + [0]
        return new_route, [sum(load_of(x) for x in t) for t in trips], True

    # Fallback: no consecutive split fits -> first-fit-decreasing
    pos = {c: i for i, c in enumerate(seq)}
    bins = []
    for c in sorted(seq, key=lambda c: -load_of(c)):
        for bn in bins:
            if bn[0] + load_of(c) <= Q + 1e-6:
                bn[0] += load_of(c); bn[1].append(c); break
        else:
            bins.append([load_of(c), [c]])
    new_route = [0]
    for _, members in bins:
        new_route += sorted(members, key=lambda c: pos[c]) + [0]
    ok = max_trips is None or len(bins) <= max_trips
    return new_route, [bn[0] for bn in bins], ok


def apply_mip_start_from_construction(main_model, construction_model, christofides_routes):
    """
    Apply construction procedure solution as MIP start to main model.

    Individual construction vehicles (members of an aggregated fleet, see
    construction_model._parent) are folded back onto their fleet; their
    routes become additional depot trips of that fleet's route in the
    period. Construction vehicles that do not exist in the main model at
    all (e.g. vehicle 1 from the construction in the deterministic binomial
    case without vss) are remapped onto -2.
    """
    start_time = time.time()

    main_vars = {var.VarName: var for var in main_model.getVars()}
    construction_vars = {var.VarName: var for var in construction_model.getVars()}
    homogeneous_agg_k = next((k for k in main_model._homok if k != -2), None)
    main_vehicles = set(main_model._vehicles)
    parent = getattr(construction_model, "_parent", {})

    def _remap(k):
        k = parent.get(k, k)          # individual vehicle -> its fleet
        if k in main_vehicles:
            return k
        # Stochastic, det_vehicles == 4: construction vehicles 1 and 2 are the
        # two members of the aggregated main-model fleet 2 (same arc costs,
        # see the range(k+1, ...) case for k == 1 in both cost blocks).
        if main_model._det_vehicles == 4 and k == 1 and 2 in main_model._homok:
            return 2
        if -2 in main_model._homok:
            return -2
        raise KeyError(f"Construction vehicle {k} has no counterpart in main model "
                       f"(vehicles={sorted(main_vehicles)})")

    print(f"Setting MIP start for {len(main_vars)} variables...")

    # Step 1: Initialize ALL variables to zero first
    for var_name, var in main_vars.items():
        var.start = 0.0

    mip_start_count = 0
    q_var_mapping = {}
    # Step 2: Set non-routing variables from construction model
    for var_name, construction_var in construction_vars.items():
        if "z" not in var_name and "x" not in var_name and "q" not in var_name and "k" not in var_name:
            if var_name in main_vars and construction_var.x > 1e-6:
                main_vars[var_name].start = round(construction_var.x, 0)
                mip_start_count += 1
        elif var_name.startswith('q['):
            if construction_var.x > 1e-6:
                indices = [int(x.strip()) for x in var_name[2:-1].split(',')]
                if len(indices) == 3:
                    i, t, k = indices
                    if i == 0:
                        continue   # streamlined model has no q[0,t,k]
                    k = _remap(k)
                    q_var_mapping[(i, t, k)] = q_var_mapping.get((i, t, k), 0) + round(construction_var.x, 0)

    for i, t, k in q_var_mapping:
        if main_model._det_vehicles == 4 and homogeneous_agg_k is not None and k in (1, 2):
            main_vars[f"q[{i},{t},{homogeneous_agg_k}]"].start = max(
                q_var_mapping.get((i, t, 1), 0),
                q_var_mapping.get((i, t, 2), 0),
            )
        else:
            main_vars[f"q[{i},{t},{k}]"].start = q_var_mapping[i, t, k]

    # Step 3: Create mappings for routing variables
    x_var_mapping = {}
    z_var_mapping = {}
    f_var_mapping = {}
    zeta_var_mapping = {}

    for var_name, var in main_vars.items():
        if var_name.startswith('x['):
            try:
                indices = [int(x.strip()) for x in var_name[2:-1].split(',')]
                if len(indices) == 4:
                    i, j, t, k = indices
                    if main_model._det_vehicles == 4 and homogeneous_agg_k is not None and k == 1 and homogeneous_agg_k != 1:
                        x_var_mapping[(i, j, t, homogeneous_agg_k)] = var
                    else:
                        x_var_mapping[(i, j, t, k)] = var
            except:
                continue
        elif var_name.startswith('z['):
            try:
                indices = [int(x.strip()) for x in var_name[2:-1].split(',')]
                if len(indices) == 3:
                    i, t, k = indices
                    z_var_mapping[(i, t, k)] = var
            except:
                continue
        elif var_name.startswith('zeta['):
            try:
                indices = [int(x.strip()) for x in var_name[5:-1].split(',')]
                if len(indices) == 2:
                    zeta_var_mapping[tuple(indices)] = var
            except:
                continue
        elif var_name.startswith('f['):
            try:
                indices = [int(x.strip()) for x in var_name[2:-1].split(',')]
                if len(indices) == 4:
                    i, j, t, k = indices
                    f_var_mapping[(i, j, t, k)] = var
            except:
                continue

    print(f"Found {len(x_var_mapping)} x variables and {len(z_var_mapping)} z variables")

    # Remap construction routes onto main-model vehicles; routes that land on
    # the same (period, vehicle) are concatenated as additional depot trips.
    if christofides_routes:
        merged = {}
        for (period, vehicle), (route, distance) in christofides_routes.items():
            key = (period, _remap(vehicle))
            route = list(route)
            if key in merged:
                prev_route, prev_dist = merged[key]
                merged[key] = (prev_route + route[1:], prev_dist + distance)
                print(f"Merged construction route (t={period}, k={vehicle}) into k={key[1]}")
            else:
                merged[key] = (route, distance)
        christofides_routes = merged

        # Split aggregated-fleet routes into trips of load <= the fleet's
        # per-trip capacity (see helper).
        Q_main = getattr(main_model, "_Q", None)
        if Q_main is not None:
            homo_cap = getattr(main_model, "_homo_cap", {})
            for (period, vehicle), (route, distance) in list(christofides_routes.items()):
                if vehicle not in main_model._homok:
                    continue
                cap_k = homo_cap.get(vehicle, Q_main)
                new_route, trip_loads, ok = _split_route_into_trips(
                    route,
                    lambda n, t=period, k=vehicle: q_var_mapping.get((n, t, k), 0),
                    cap_k,
                    max_trips=main_model._homok[vehicle],
                    arc_cost=lambda i, j, k=vehicle: main_model._c.get(
                        (i, j, k), main_model._dist.get((i, j), 0.0)),
                )
                if new_route != list(route):
                    print(f"Split route (t={period}, k={vehicle}) {list(route)} -> {new_route}, "
                          f"trip loads {trip_loads} (cap={cap_k})")
                if not ok:
                    print(f"WARNING: route (t={period}, k={vehicle}) needs {len(trip_loads)} trips "
                          f"> homo_k={main_model._homok[vehicle]}; MIP start will likely be rejected")
                christofides_routes[(period, vehicle)] = (new_route, distance)

    # Step 4: Set routing variables based on Christofides routes
    route_vars_set = 0
    used_edges = set()
    used_nodes = set()
    routes_homo_k = {}
    zeta_single = {}   # single-vehicle categories used in a period

    if christofides_routes:
        print("Setting route variables from Christofides solution...")
        for (period, vehicle), (route, distance) in christofides_routes.items():

            med_homo_vehicle = vehicle
            if main_model._det_vehicles == 4 and homogeneous_agg_k is not None and vehicle in (1, 2) and vehicle != homogeneous_agg_k:
                vehicle = homogeneous_agg_k

            if vehicle in main_model._homok:
                if (period, vehicle) not in routes_homo_k:
                    routes_homo_k[(period, vehicle)] = 0.0
            if vehicle == -2:
                routes_homo_k[(period, vehicle)] = 0.0

            if vehicle not in main_model._homok and 0 in route:
                zeta_single[(period, vehicle)] = 1.0
            for node in route:
                if (node, period, vehicle) in z_var_mapping:
                    z_var_mapping[(node, period, vehicle)].start = 1.0
                    used_nodes.add((node, period, vehicle))
                    route_vars_set += 1

            print(f"Setting route variables for Period {period}, Vehicle {vehicle}: {route}")

            # Per-trip load: flow leaving the depot carries only that trip's load
            trip_load = {}
            if vehicle in main_model._homok:
                cur_start, cur_load = None, 0
                for pos, node in enumerate(route):
                    if node == 0:
                        if cur_start is not None:
                            trip_load[cur_start] = cur_load
                        cur_start, cur_load = pos, 0
                    else:
                        cur_load += q_var_mapping.get((node, period, med_homo_vehicle), 0)
                print(f"Trip loads: {list(trip_load.values())}")

            remaining = 0
            for pos in range(len(route) - 1):
                node_from = route[pos]
                node_to = route[pos + 1]
                if (node_from, node_to, period, vehicle) in x_var_mapping:
                    if vehicle in main_model._homok:
                        if node_from == 0:
                            routes_homo_k[period, vehicle] += 1.0
                            remaining = trip_load.get(pos, 0)
                        else:
                            remaining -= q_var_mapping.get((node_from, period, med_homo_vehicle), 0)
                        if (node_from, node_to, period, med_homo_vehicle) in f_var_mapping:
                            f_var_mapping[(node_from, node_to, period, med_homo_vehicle)].start = max(remaining, 0)
                    x_var_mapping[(node_from, node_to, period, vehicle)].start = 1.0
                    used_edges.add((node_from, node_to, period, vehicle))
                    route_vars_set += 1

    for period, vehicle in routes_homo_k:
        zeta_var_mapping[(period, vehicle)].start = routes_homo_k[period, vehicle]
        print(f" Set zeta[{period},{vehicle}] = {routes_homo_k[period, vehicle]}")
    for (period, vehicle), val in zeta_single.items():
        if (period, vehicle) in zeta_var_mapping:
            zeta_var_mapping[(period, vehicle)].start = val

    # Step 5: Explicitly set all unused routing variables to zero
    unused_x_vars = 0
    unused_z_vars = 0
    for key, var in x_var_mapping.items():
        if key not in used_edges:
            var.start = 0.0
            unused_x_vars += 1
    for key, var in z_var_mapping.items():
        if key not in used_nodes:
            var.start = 0.0
            unused_z_vars += 1

    print(f"MIP Start Summary:")
    print(f"  Non-routing variables set: {mip_start_count}")
    print(f"  Route variables set to 1: {route_vars_set}")
    print(f"  Unused x variables set to 0: {unused_x_vars}")
    print(f"  Unused z variables set to 0: {unused_z_vars}")
    print(f"  Total variables: {len(main_vars)}")
    print(f"  MIP start setup time: {time.time() - start_time:.2f} seconds")

    return True

def create_main_model_with_mipstart(file_path, main_model, recourse_gamma=3, stoch=True,
                                    binom=False, binom_p=0, q_factor=1.0,
                                    variable_cost=False, fixed_own=0, fixed_crowd=0,
                                    variable_crowd_factor=0.0, r_payment=0, vss=False):
    """
    Create main model with MIP start from construction procedure using generate_initial_solution
    
    Args:
        file_path: Path to instance file
        recourse_gamma: Recourse cost multiplier  
        stoch: Whether to use stochastic setting
        vss: EVP/VSS setting (construction also builds the crowd fleet 1)
        
    Returns:
        tuple: (construction_success, construction_time)
    """
    construction_success = False
    construction_model = None
    christofides_routes = None
    
    print(f"Running construction procedure for {file_path}")
    start_time = time.time()
    
    # Use your generate_initial_solution function
    construction_model, christofides_routes = generate_initial_solution(
        file_path,
        recourse_gamma=recourse_gamma,
        stoch=stoch,
        het_model=True,
        binom=binom,
        binom_p=binom_p,
        q_factor=q_factor,
        variable_cost=variable_cost,
        fixed_own=fixed_own,
        fixed_crowd=fixed_crowd,
        variable_crowd_factor=variable_crowd_factor,
        r_payment=r_payment,
        vss=vss,
    )
    
    construction_time = time.time() - start_time
    
    if construction_model.SolCount > 0:
        print(f"Construction procedure found solution in {construction_time:.2f} seconds")
        print(f"Construction objective: {construction_model.ObjVal:.2f}")
        construction_success = True
    else:
        print(f"Construction procedure failed to find solution in {construction_time:.2f} seconds")
        construction_success = False
                

    
    # Apply MIP start if construction was successful
    print("Applying construction solution as MIP start...")
    mip_start_applied = apply_mip_start_from_construction(
        main_model, 
        construction_model, 
        christofides_routes
    )
    construction_time = time.time() - start_time
    
    if mip_start_applied:
        print("MIP start successfully applied to main model")
    else:
        print("Failed to apply MIP start to main model")
        construction_success = False
    
    # Clean up construction model
    try:
        construction_model._env.close()
    except:
        pass
    
    return construction_success,construction_time
 

def binomial_distribution(p,k,M=100):
    """
    calculates discrete binomial distribution, 
    k is number of expected vehicles, M is the 
    pool and p is the probabiltiy of success
    """
    return comb(M, k) * (p**k) * ((1 - p)**(M - k))

def binomial_cdf(p, k, M=100):
    return sum(comb(M, i) * (p**i) * ((1 - p)**(M - i)) for i in range(k + 1))




def build_result_csv_path(instance_path, setting_name, setting,
                          suffix="", calc_root=False, mipstart=True):
    """
    The single source of truth for a given (instance, setting, suffix,
    root) combination's result CSV. Used both to WRITE it (in run_model2)
    and to CHECK whether it already exists (the __main__ skip-if-done
    check and --count-remaining). Keeping it in one place means those
    call sites can never disagree about a path.

    Note: keyed on setting["recourse_gamma"] from the preset (not the
    local recourse_gamma inside run_model2, which the deterministic path
    zeroes out) so the skip-check and the write always agree.
    """
    instance_name = os.path.basename(instance_path).replace(".dat", "")
    rg = setting["recourse_gamma"]
    parts = [f"model4_{instance_name}", setting_name, f"rg{rg}"]
    if not mipstart:
        # Own tag so a no-warm-start run never collides with (or is
        # skipped because of) a warm-start run of the same combination.
        parts.append("nows")
    if calc_root:
        parts.append("root")
    if suffix:
        parts.append(suffix)
    return os.path.join("results", "_".join(parts) + ".csv")

ROUTE_COLORS = {-2: "black", -1: "grey", 0: "grey", 1: "tab:blue", 2: "tab:orange",
                3: "tab:green", 4: "tab:red", 5: "tab:purple", 6: "tab:brown"}


def plot_solution_routes(solution, coordinates, dist, title="", out=None,
                         loads=None, node_labels=False):
    """
    Plot the routes of a solved model, one panel per period.

    solution    : list of arcs (i, j, t, k) with x[i,j,t,k] = 1
    coordinates : {node: [x, y]} for ALL nodes (unvisited ones drawn grey)
    dist        : {(i, j): distance}
    loads       : optional {(t, k): delivered quantity}, shown per panel
    out         : file to save (png/pdf/svg); None opens a window
    """
    color = lambda k: ROUTE_COLORS.get(k, plt.cm.tab20(abs(k) % 20))
    periods = sorted({e[2] for e in solution})
    if not periods:
        print("plot_solution_routes: no arcs to plot.")
        return None

    fig, axes = plt.subplots(len(periods), 1, figsize=(5, 4.2 * len(periods)),
                             squeeze=False, sharex=True, sharey=True)
    cust = [coordinates[n] for n in coordinates if n != 0]
    used = set()

    for r, t in enumerate(periods):
        ax = axes[r][0]
        ax.scatter(*zip(*cust), s=14, c="lightgrey", zorder=1)
        ax.scatter(*coordinates[0], s=90, marker="s", c="gold",
                   edgecolors="black", zorder=4)
        arcs = [e for e in solution if e[2] == t]
        for i, j, _, k in arcs:
            used.add(k)
            ax.annotate("", xy=coordinates[j], xytext=coordinates[i], zorder=3,
                        arrowprops=dict(arrowstyle="->", color=color(k), lw=1.3,
                                        shrinkA=3, shrinkB=3))
            if j != 0:
                ax.scatter(*coordinates[j], s=18, c=[color(k)], zorder=2)
        if node_labels:
            for n, (x, y) in coordinates.items():
                ax.annotate(str(n), (x, y), fontsize=6, xytext=(2, 2),
                            textcoords="offset points", zorder=5)
        txt = (f"dist={sum(dist[i, j] for i, j, _, _ in arcs):.0f}  "
               f"trips={sum(1 for e in arcs if e[0] == 0)}")
        if loads:
            txt += "\nload " + "  ".join(f"k{k}={l:.0f}" for (tt, k), l
                                         in sorted(loads.items()) if tt == t)
        ax.text(0.01, 0.99, txt, transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(fc="white", ec="none", alpha=0.7))
        ax.set_ylabel(f"t = {t}")
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=7)

    axes[0][0].set_title(title, fontsize=10)
    handles = [Line2D([0], [0], color=color(k), lw=2,
                      label="own fleet (-2)" if k == -2 else f"vehicle {k}")
               for k in sorted(used)]
    handles.append(Line2D([0], [0], marker="s", color="w", markerfacecolor="gold",
                          markeredgecolor="black", markersize=9, label="depot"))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 3),
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    if out:
        plt.show()
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved route plot {out}")
        return out
    plt.show()
    return None


def run_model2(file_path, setting, results=None, setting_name="base", suffix="", plot=False):
    # results defaults to None (not a shared mutable []).
    if results is None:
        results = []
    print(file_path)
    NEG_OUT_PREMIUM = False
    recourse_gamma = setting["recourse_gamma"]
    fixed_own = setting["fixed_own"]
    fixed_crowd = setting["fixed_crowd"]
    variable_crowd_factor = setting["variable_crowd_factor"]
    r_payment = setting["r_payment"]
    stoch = setting["stoch"]
    MIPstart = setting["MIPstart"]
    root_node = setting["calc_root"]
    # Initialise VARIABLE_COST so it is always defined.
    VARIABLE_COST = False
    if setting["VARIABLE_COST"]>0:
        VARIABLE_COST = True
    BINOM = setting["binom_dist"]
    binom_p = setting["binom_p"]
    q_factor = setting.get("q_factor", 1.0)
    vss_evp = setting.get("vss",False)
    
    
    instance_type_id = file_path.split('_')[-1].split('.')[0]
    dataFile = parse_mvprp_instance(file_path)
    
    
    
    num_nodes,num_vehicles, num_days, Q = dataFile["num_nodes"],dataFile["num_vehicles"],dataFile["periods"],dataFile["Q"]
    
    depot = dataFile["supplier"]
    
    # Read remaining rows as customers
    customers = dataFile["retailers"]
        
    # List of nodes including the depot node 1
    nodes = [*range(num_nodes)]
    
    # Convert to DataFrame
    customers_df = pd.DataFrame(customers)
    
    customers_df = input_ordering_demand(customers_df, nodes)
    
    # Display parsed data
    print("General Information:")
    print(f"Number of nodes: {num_nodes}, Days Considered: {num_days}, Transport Capacity: {Q}\n")
    print("Depot Information:")
    print(depot, "\n")
    print("Customers DataFrame:")
    print(customers_df)
    
    Q = Q
    
    customers_df["points"] = customers_df[["x","y"]].values.tolist()
    
    coordinates = customers_df.set_index("id")["points"].to_dict()
    coordinates[0] = [depot["x"],depot["y"]]
    
    holding_costs = customers_df.set_index("id")["inv_cost"].to_dict()
    holding_costs[0] = depot["inv_cost"]
    
    
    
    
    customers = [*range(1,num_nodes)]
    
    # Every day farms requirements
    periods = [*range(1,num_days+1)]
    periodsI = [*range(0,num_days+1)]
    
        
    daily_demand = {(i,t):customers_df.set_index("id")["demand"].to_dict()[i] for i in customers for t in periods}
    
    homo_k = {}
    
    Q2 = round(Q*q_factor,0)
    
    if stoch == True:
        if BINOM==False:
            if num_vehicles == 4:
                homo_k[2] = 2
    
    if stoch == True:
        if num_vehicles == 2:
            vehicles = [num_vehicles-2,num_vehicles-1,num_vehicles,num_vehicles+1,num_vehicles+2]
            probabilities = {num_vehicles-2:0.1,num_vehicles-1:0.2,num_vehicles:0.4,num_vehicles+1:0.2,num_vehicles+2:0.1}
        else:
            probabilities = {num_vehicles-2:0.1,num_vehicles-1:0.2,num_vehicles:0.4,num_vehicles+1:0.2,num_vehicles+2:0.1}
            vehicles = [num_vehicles-2,num_vehicles-1,num_vehicles,num_vehicles+1,num_vehicles+2]
        
        det_vehicles = num_vehicles
        num_vehicles = det_vehicles+2
        if BINOM:
            num_vehicles = 4
            probabilities = {}
            vehicles = []
            for k in range(1,num_vehicles+1):
                probabilities[k] = round(binomial_distribution(binom_p,k),4)
                vehicles.append(k)
            #homo_k[0] = num_vehicles
            if Q2<Q-1:
                homo_k[-2] = det_vehicles
                vehicles = [-2]+vehicles
            else:
                vehicles = vehicles
    else:
        det_vehicles = num_vehicles
        num_vehicles = num_vehicles+2
        vehicles = [*range(1,num_vehicles+1)]
        if BINOM:
            num_vehicles = 4
            probabilities = {}
            vehicles = []
            #homo_k[0] = num_vehicles
            homo_k[-2] = det_vehicles
            vehicles = [-2]
            if vss_evp:
                num_vehicles = EVP_CROWD_FLEET_SIZE
                homo_k[1] = num_vehicles
                vehicles = [-2,1]
            
    
    initial_inv = customers_df.set_index("id")["start_inv"].to_dict()
    initial_inv[0] = depot["start_inv"] 
    inv_cap = customers_df.set_index("id")["max_inv"].to_dict()
    inv_cap[0] = depot["max_inv"]
    
    
    production_capacity = {t:depot["prod_capacity"] for t in periods}
    
    var_prod_cost = depot["var_prod_cost"]
    
    setup_prod_cost = depot["setup_prod_cost"]
    
    
    

    
    def distance(city1, city2):
        c1 = coordinates[city1]
        c2 = coordinates[city2]
        diff = (c1[0]-c2[0], c1[1]-c2[1])
        return np.round(math.sqrt(diff[0]*diff[0]+diff[1]*diff[1]),0)
    
    dist = {(c1, c2): distance(c1, c2) for c1 in nodes for c2 in nodes if c1!=c2}
    
    
    #recourse costs
    #recourse costs
    r = {i:r_payment for i in nodes}
    r[0] = 0
    if stoch == True:
        if VARIABLE_COST==False:
            r = {}
            for i in customers:
                r[i] = dist[0,i]*recourse_gamma
            #test negative recourse
            """
            for i in customers[:4]:
                r[i] = -dist[0,i]*0.5
            for i in customers[4:]:
                r[i] = dist[0,i]*recourse_gamma"""
            c = {}
            for k in vehicles:
                for i in nodes:
                    for j in nodes:
                        if i!=j:
                            if j>0:
                                if k>0:
                                    if det_vehicles==4 and k==1:
                                        c[i,j,k] = dist[i,j]*sum(probabilities[l] for l in range(k+1,num_vehicles+1))+r[j]*(1-sum(probabilities[l] for l in range(k+1,num_vehicles+1)))
                                    else:
                                        c[i,j,k] = dist[i,j]*sum(probabilities[l] for l in range(k,num_vehicles+1))+r[j]*(1-sum(probabilities[l] for l in range(k,num_vehicles+1)))
                                else:
                                    c[i,j,k] = r[j]
                            else:
                                if k>0:
                                    if det_vehicles==4 and k==1:
                                        c[i,j,k] = dist[i,j]*sum(probabilities[l] for l in range(k+1,num_vehicles+1))
                                    else:
                                        c[i,j,k] = dist[i,j]*sum(probabilities[l] for l in range(k,num_vehicles+1))
                                else:
                                    c[i,j,k] = 0
        else:
            #base setting Torres
            
            c = {}
            if BINOM:
                for k in vehicles:
                    for i in nodes:
                        for j in nodes:
                            if i!=j:
                                if i>0:
                                    if k>0:
                                        c[i,j,k] = (dist[i,j]+r[j])*recourse_gamma*binomial_cdf(binom_p,k-1)+(1-binomial_cdf(binom_p,k-1))*(variable_crowd_factor*distance(i,j)+r[j])
                                    else:
                                        c[i,j,k] =  (dist[i,j]+r[j])*recourse_gamma
                                else:
                                    if k>0:
                                        c[i,j,k] =(fixed_own+dist[i,j]+r[j])*recourse_gamma*binomial_cdf(binom_p,k-1)+(1-binomial_cdf(binom_p,k-1))*(fixed_crowd+variable_crowd_factor*distance(i,j)+r[j])
                                    else:
                                        c[i,j,k] = (fixed_own+dist[i,j]+r[j])*recourse_gamma
                #deterministic variable cost, all vehicles by own company
                for i in nodes:
                    for j in nodes:
                        if i!=j:
                            if i==0:
                                c[i,j,-2] = dist[i,j]+fixed_own
                            else:
                                c[i,j,-2] = dist[i,j]
            else:
                for k in vehicles:
                    for i in nodes:
                        for j in nodes:
                            if i!=j:
                                if i>0:
                                    if k>0:
                                        if det_vehicles==4 and k==1:
                                            c[i,j,k] = (dist[i,j]+r[j])*recourse_gamma*(1-sum(probabilities[l] for l in range(k+1,num_vehicles+1)))+(sum(probabilities[l] for l in range(k+1,num_vehicles+1))*(variable_crowd_factor*distance(i,j)+r[j]))
                                        else:
                                            c[i,j,k] = (dist[i,j]+r[j])*recourse_gamma*(1-sum(probabilities[l] for l in range(k,num_vehicles+1)))+(sum(probabilities[l] for l in range(k,num_vehicles+1))*(variable_crowd_factor*distance(i,j)+r[j]))
                                    else:
                                        c[i,j,k] =  (dist[i,j]+r[j])*recourse_gamma
                                else:
                                    if k>0:
                                        if det_vehicles==4 and k==1:
                                            c[i,j,k] = (fixed_own+dist[i,j]+r[j])*recourse_gamma*(1-sum(probabilities[l] for l in range(k+1,num_vehicles+1)))+(sum(probabilities[l] for l in range(k+1,num_vehicles+1))*(fixed_crowd+variable_crowd_factor*distance(i,j)+r[j]))
                                        else:
                                            c[i,j,k] =(fixed_own+dist[i,j]+r[j])*recourse_gamma*(1-sum(probabilities[l] for l in range(k,num_vehicles+1)))+(sum(probabilities[l] for l in range(k,num_vehicles+1))*(fixed_crowd+variable_crowd_factor*distance(i,j)+r[j]))
                                    else:
                                        c[i,j,k] = (fixed_own+dist[i,j]+r[j])*recourse_gamma
    else:
        if VARIABLE_COST==False:
            recourse_gamma = 0
            recourse_gamma = 0
            fixed_own = 0
            fixed_crowd = 0
            variable_cost = 0.0
            c = {(c1, c2,k): dist[c1, c2] for c1 in nodes for c2 in nodes if c1!=c2 for k in vehicles}
        else:
            #deterministic variable cost, all vehicles by own company
            c = {(c1, c2,k): dist[c1,c2]+r[c2] for c1 in nodes for c2 in nodes if c1!=c2 for k in vehicles}
            for k in vehicles:
                for j in customers:
                    c[0,j,k] = c[0,j,k]+fixed_own
            if BINOM:
                c = {}
                for i in nodes:
                    for j in nodes:
                        if i!=j:
                            if i==0:
                                c[i,j,-2] = dist[i,j]+fixed_own
                                if vss_evp:
                                    c[i,j,1] = dist[i,j]*variable_crowd_factor+fixed_crowd
                            else:
                                c[i,j,-2] = dist[i,j]
                                if vss_evp:
                                    c[i,j,1] = dist[i,j]*variable_crowd_factor
                    
    def check_negative_outsourcing_premium(vehicles,c,homo_k):
        non_negative = True
        for i in customers:
            if non_negative==False:
                break
            for k in vehicles[1:]:
                if k>1:
                    if c[0,i,k]+c[i,0,k]<c[0,i,k-1]+c[i,0,k-1]-1e-4:
                        non_negative = False
                        break
        if non_negative == True:
            return vehicles, c,homo_k, False
        else:
            vehicles = [-1]+vehicles
            if VARIABLE_COST==False:
                for i in nodes:
                    for j in nodes:
                        if i!=j:
                            if i>0:
                                c[i,j,-1] = r[i]
                            else:
                                c[i,j,-1] = 0
            else:
                for i in nodes:
                    for j in nodes:
                        if i!=j:
                            if i>0:
                                c[i,j,-1] =  (dist[i,j]+r[j])*recourse_gamma
                            else:
                                c[i,j,-1] = (fixed_own+dist[i,j]+r[j])*recourse_gamma
        homo_k[-1] = num_vehicles
        return vehicles,c,homo_k, True
    
    if stoch==True:
        vehicles,c,homo_k, NEG_OUT_PREMIUM = check_negative_outsourcing_premium(vehicles,c,homo_k)
    
    if NEG_OUT_PREMIUM==False:
        print("No negative outsourcing Premiums!")
    else:
        print("Negative outsourcing Premiums!")
    
    # Per-trip capacity of each aggregated fleet (computed AFTER homo_k is
    # final, incl. a possible -1 from the outsourcing check). Own/other
    # fleets keep Q; in the EVP/VSS setting the aggregated crowd fleet
    # (k=1) gets Q2 = q_factor*Q.
    homo_cap = {k: Q for k in homo_k}
    if vss_evp and 1 in homo_k:
        homo_cap[1] = Q2
    # Capacity of single (non-aggregated) vehicles: Q2 in the binomial
    # settings (crowd vehicles), Q otherwise -- as before.
    Q_ind = Q2 if BINOM else Q
    
    t1 = num_days
    for t in periods:
        t_temp = sum(max(0,sum(daily_demand[i,j]-initial_inv[i] for j in range(t,num_days+1))-initial_inv[0]) for i in customers)
        if t_temp>0:
            if t_temp<t1:
                t1 = t_temp
    print(t1)
    
    t2i = {}
    for i in customers:
        t_i = num_days
        for t in periods:
            t_temp = max(sum(daily_demand[i,j]-initial_inv[i] for j in range(1,t+1)),0)
            if t_temp>0:
                if t_temp<t_i:
                    t_i = t_temp
        t2i[i] = t_i
    t2 = min(t2i.values())

    kt = sum(max(0,sum(daily_demand[i,j]-initial_inv[i] for j in range(1,t2+1))) for i in customers)    
    
    
    
    # Create the model object m
    env = gp.Env()
    if stoch==True:
        model_type = "stoch"
    else:
        model_type = "determ"
    if VARIABLE_COST==True:
        cost_type= "var_cost"
    else:
        cost_type = "fixed_cost"
    model_name = f'model4_HPRP_comb_{model_type}_{cost_type}_streamlined'
    if MIPstart == True:
        model_name += "_MIPstart"
    m = gp.Model(model_name, env=env)
    
    # Decision variables: 
    
    # Edge variables = 1, if customer i is visited after h in period t by vehicke k
    var_x = m.addVars(dist, periods,vehicles, vtype=GRB.BINARY, name='x')
    #binary variable = 1 if setup occurs in period t
    var_y = m.addVars(periods, vtype=GRB.BINARY, name='y')
    if len(homo_k)>0:
        var_f = m.addVars(dist,periods,homo_k,lb=0.0, ub=max(homo_cap.values()), vtype=GRB.CONTINUOUS, name='f')
    #quantity produced in period t
    var_p = m.addVars(periods,lb=0.0, vtype=GRB.CONTINUOUS, name='p')
    #quantity of inventory at node i in period t
    var_I = m.addVars(nodes,periodsI,lb=0.0, vtype=GRB.CONTINUOUS, name='I')
    # (53) quantity delivered to retailer i in period t by category k
    var_q = m.addVars(customers,periods, vehicles,lb=0.0, vtype=GRB.CONTINUOUS, name='q')
    # (54) 1 if retailer i is visited in period t by category k
    var_z = m.addVars(customers,periods, vehicles, vtype=GRB.BINARY, name='z')
    # (56) number of vehicles of category k used in period t,
    #      zeta[t,k] in {0,...,khat_k}; khat_k = 1 for single-vehicle categories
    khat = {k: homo_k.get(k, 1) for k in vehicles}
    var_zeta = m.addVars(periods, vehicles, lb=0.0, vtype=GRB.INTEGER, name='zeta')
    for t in periods:
        for k in vehicles:
            var_zeta[t,k].UB = khat[k]
    # per-vehicle capacity of category k (homo_cap for aggregated fleets,
    # Q_ind for single vehicles, as in het_prp.py)
    cap = {k: (homo_cap[k] if k in homo_k else Q_ind) for k in vehicles}
    
    
    
    m.modelSense = GRB.MINIMIZE
    fixed_production_costs = quicksum(setup_prod_cost*var_y[t] for t in periods)
    variable_production_costs = quicksum(var_prod_cost*var_p[t] for t in periods)
    inventory_holding_costs = quicksum(holding_costs[i]*var_I[i,t] for i in nodes for t in periods)
    routing_costs = quicksum(c[i,j,k] * var_x[i, j,t,k] for i in nodes for j in nodes if i!=j for t in periods for k in vehicles)
    m.setObjective(fixed_production_costs +variable_production_costs+inventory_holding_costs+routing_costs)
    
    # (36)-(40)
    m.addConstrs((var_I[0,t-1]+var_p[t] == var_I[0,t]+quicksum(var_q[i,t,k] for i in customers for k in vehicles) for t in periods), name="Inventory balance at plant")
    m.addConstrs((var_I[i,t-1]+quicksum(var_q[i,t,k] for k in vehicles) == var_I[i,t]+daily_demand[i,t] for i in customers for t in periods), name="Inventory balance at customers")
    m.addConstrs((var_I[0,t] <= inv_cap[0] for t in periods), name="Inventory balance at plant")
    m.addConstrs((var_I[i,t-1]+quicksum(var_q[i,t,k] for k in vehicles) <= inv_cap[i] for i in customers for t in periods), name="Inventory capacity at client after delivery")
    m.addConstrs((var_p[t] <= min(production_capacity[t],sum(daily_demand[i,l] for i in customers for l in periods[t-1:]))*var_y[t] for t in periods), name="Production capacity at plant")
    # (41) q[i,t,k] <= B''_it z[i,t,k],  B''_it = min{L_i, cap_k, remaining demand}
    m.addConstrs((var_q[i,t,k] <= min(inv_cap[i],cap[k],sum(daily_demand[i,l] for l in periods[t-1:]))*var_z[i,t,k] for i in customers for t in periods for k in vehicles), name="Delivery limit")
    # (42) visit link
    m.addConstrs((quicksum(var_x[i,j,t,k] for j in nodes if j!=i) == var_z[i,t,k] for i in customers for t in periods for k in vehicles), name="customer visit link")
    # (44) each retailer served by at most one category per period
    m.addConstrs((quicksum(var_z[i,t,k] for k in vehicles)<=1 for i in customers for t in periods), name="customer visit at most once")
    # (45) degree at retailers
    m.addConstrs((quicksum(var_x[i,j,t,k] for j in nodes if j!=i)+quicksum(var_x[j,i,t,k] for j in nodes if j!=i) == 2*var_z[i,t,k] for i in customers for t in periods for k in vehicles), name="degree constraints at client")
    # (46) degree at the plant = 2 * number of vehicles used, all categories
    m.addConstrs((quicksum(var_x[0,j,t,k] for j in customers)+quicksum(var_x[j,0,t,k] for j in customers) == 2*var_zeta[t,k] for t in periods for k in vehicles), name="degree constraints at plant")
    # (77) a retailer can only be visited by a category that is used
    m.addConstrs((var_z[i,t,k] <= var_zeta[t,k] for i in customers for t in periods for k in vehicles), name="z inequality")
    # (43) capacity of category k: at most zeta[t,k] vehicles of capacity cap_k
    m.addConstrs((quicksum(var_q[i,t,k] for i in customers) <= cap[k]*var_zeta[t,k] for k in vehicles for t in periods), name="Capacity Constraints")

    # (78) dominance-based ordering: category k only used if at least one
    # vehicle of category k-1 is used (same category chains as the
    # z[0,t,k] <= z[0,t,k-1] / z[0,t,3] <= k[t,2] constraints in het_prp.py).
    def add_dominance(chain, cname):
        m.addConstrs((var_zeta[t,k] <= khat[k]*var_zeta[t,k-1] for t in periods for k in chain), name=cname)

    if BINOM:
        if stoch==True:
            if NEG_OUT_PREMIUM==False:
                add_dominance([k for k in vehicles if k>1], "dominance")
    else:
        if stoch==True and  det_vehicles==2:
            if NEG_OUT_PREMIUM==False:
                add_dominance(vehicles[2:], "dominance")
            else:
                real_vehicles = vehicles[1:]
                add_dominance(real_vehicles[2:], "dominance")
        elif stoch==True and  det_vehicles==4:
            add_dominance([k for k in vehicles if k>=3], "dominance")
        else:
            if stoch==False:
                m.addConstrs((var_z[i,t,k]   <= quicksum(var_z[l,t,k-1] for l in customers if l<i) for i in customers[1:] for t in periods for k in vehicles[1:]), name="vehicle_symmetry2")
            if NEG_OUT_PREMIUM==False:
                add_dominance(vehicles[1:], "dominance")
            else:
                real_vehicles = vehicles[1:]
                add_dominance(real_vehicles[1:], "dominance")
    #m.addConstrs((quicksum(var_x[1,j,t,k] for j in customers)== var_k[t,k] for t in periods for k in vehicles), name="degree constraints at depot 1")
    #m.addConstrs((quicksum(var_x[j,1,t,k] for j in customers)== var_k[t,k] for t in periods for k in vehicles), name="degree constraints at depot 2")
    #m.addConstrs((var_z[i,t,k] <= var_k[t,k]  for t in periods for i in customers for k in vehicles), name="Customer only visited in period t if at least one vehicle leaves the plant")
    
    #no symmetric Costs by definition!
    #m.addConstrs((quicksum(j*var_x[0,j,t,k] for j in customers)  <= quicksum(j*var_x[j,0,t,k] for j in customers)  for t in periods for k in vehicles), name="symmetric_cost_symmetries")
    
    
    m.addConstrs((var_x[i,j,t,k]+var_x[j,i,t,k]  <= var_z[i,t,k] for i in customers for j in customers if j!=i for t in periods for k in vehicles if (k>0 or k==-2)), name="subtours of size 2")
        
    
    """
    m.addConstrs((quicksum(var_x[1,j,t,k] for j in customers)<= 1 for t in periods for k in vehicles), name="degree constraints at depot 0")
    m.addConstrs((quicksum(var_x[1,j,t,k] for j in customers for k in vehicles)== var_k[t] for t in periods), name="degree constraints at depot 1")
    m.addConstrs((quicksum(var_x[j,1,t,k] for j in customers for k in vehicles) == quicksum(var_x[1,j,t,k] for j in customers for k in vehicles) for t in periods), name="degree constraints at depot 2")
    m.addConstrs((var_z[i,t] <= var_k[t]  for t in periods for i in customers), name="Customer only visited in period t if at least one vehicle leaves the plant")
    """
    #initialize initial inventory
    m.addConstrs(var_I[i,0]==initial_inv[i] for i in nodes)
    
    
    #Valid in equalities
    """
    m.addConstr(quicksum(var_y[t] for t in range(1,t1+1))>= 1)
    m.addConstr(quicksum(var_z[0,t,k] for k in vehicles for t in range(1,t2+1))>= float(np.ceil(kt/Q)))
    
    m.addConstrs((var_I[i,t-s-1] >= quicksum(daily_demand[i,t-j] for j in range(0,s+1))*(1-quicksum(var_z[i,t-j,k] for k in vehicles for j in range(0,s+1))) for i in customers for t in periods for s in range(0,t)), name="Inventory inequality")

    m.addConstrs((var_z[i,t,k] <=var_z[0,t,k] for i in customers for t in periods for k in vehicles ), name="routing inequality")
    m.addConstrs((var_x[i,j,t,k] <=var_z[i,t,k] for i in customers for j in customers if j!=i for t in periods for k in vehicles ), name="routing inequality x")
    m.addConstrs((var_x[i,j,t,k] <=var_z[j,t,k] for i in customers for j in customers if j!=i for t in periods for k in vehicles ), name="routing inequality x")
    """
    if NEG_OUT_PREMIUM==True:
        m.addConstrs((quicksum(var_x[0,j,t,k] for k in vehicles for j in customers)<=num_vehicles for t in periods), name="vehicle_limit")
    
    if len(homo_k)>0:
        #flow of homogenous vehicles
        m.addConstrs((quicksum(var_f[j,i,t,k] for j in nodes if j!=i)-quicksum(var_f[i,j,t,k] for j in nodes if j!=i)  == var_q[i,t,k] for i in customers for t in periods for k in homo_k), name="Capacity Flow")
        
        
        m.addConstrs((quicksum(var_f[j,i,t,k] for j in nodes if j!=i)-quicksum(var_f[i,j,t,k] for j in nodes if j!=i)  == -quicksum(var_q[l,t,k] for l in customers) for i in [0] for t in periods for k in homo_k), name="Capacity Flow Depot")
    
    
    
        #m.addConstrs((quicksum(var_f[i,j,t] for j in nodes if j!=i)  <= ((Q*var_z[i,t,k])-var_q[i,t,k]) for i in customers for j in nodes if j!=i for t in periods for k in homo_k), name="Capacity Flow Max")
        
        # Per-trip capacity of fleet k: homo_cap[k] (Q2 for the EVP crowd fleet).
        m.addConstrs((var_f[i,j,t,k]  <= homo_cap[k]*var_x[i,j,t,k]  for i in nodes for j in nodes if i!=j for t in periods for k in homo_k), name="Capacity Flow Max Depot")


    
    m._x = var_x
    m._z = var_z
    m._zeta = var_zeta
    m._k = var_zeta   # alias, kept for code that still refers to model._k
    m._q = var_q
    m._I = var_I
    m._p = var_p
    m._y = var_y
    m._homo_cap = homo_cap   # per-trip capacity per fleet (MIP-start trip split)
    m._c = c
    m._dist = dist
    m._med = det_vehicles
    m._r = r
    m._periods = periods
    m._vehicles = vehicles
    m._nodes = nodes
    m._customers = customers
    m._num_nodes = num_nodes
    m._cb_lastnode = 0
    # Reporting only (does not affect the search): counts of separated cuts
    # and callback invocations, reported in the result CSV.
    m._n_cuts_mipsol = 0    # cuts added from integer solutions (MIPSOL)
    m._n_cuts_mipnode = 0   # cuts added from node relaxations (MIPNODE)
    m._n_cb_mipsol = 0      # times the MIPSOL callback fired
    m._n_cb_mipnode = 0     # times the MIPNODE separation block ran
    m._homok = homo_k
    m._det_vehicles = det_vehicles
    m._Q = Q   # needed by apply_mip_start_from_construction to split -2 trips
    
    #m.write("model.lp")
    m.params.LazyConstraints = 1
    m.params.TimeLimit = 3600
    m.params.Threads = 16
    #m.params.MIPFocus = 3
    m._last_node = 0
    m._cb_last_lower_bound = 0
    m._cb_last_ub = np.inf
    if root_node==True:
        m.params.NodeLimit = 1
    m.update()
    if MIPstart==True:
        m.params.StartNumber = 0
        created, construction_runtime = create_main_model_with_mipstart(
            file_path, m, recourse_gamma=recourse_gamma, stoch=stoch,
            binom=BINOM, binom_p=binom_p, q_factor=q_factor,
            variable_cost=VARIABLE_COST, fixed_own=fixed_own,
            fixed_crowd=fixed_crowd,
            variable_crowd_factor=variable_crowd_factor,
            r_payment=r_payment, vss=vss_evp)
        m.params.TimeLimit = (3600)-construction_runtime
        m.update()
    m.optimize(callback=cb)
    
    #if m.status==3:
     #  m.computeIIS()
      # m.write("infeasible_model.ilp")
      
    
      
    def check_tour_capacity(x_arcs):
        i = 0
        j = None
        sorted_tour = []
        customers = set()
        while j!=0:
            for e in x_arcs:
                if e[0]==i:
                    i = e[1]
                    if i!=0:
                        customers.add(i)
                    j = i
                    sorted_tour.append(e)
                    break
        return sorted_tour
    
    def parse_solution_to_routes(solution_tuples):
        """
        Parse solution tuples into separate routes by (period, vehicle)
        """
        # Group edges by (period, vehicle)
        routes_by_tk = defaultdict(list)
        
        for node1, node2, period, vehicle in solution_tuples:
            key = (period, vehicle)
            routes_by_tk[key].append((node1, node2))
        
        # Convert to ordered routes
        ordered_routes = {}
        
        for (period, vehicle), edges in routes_by_tk.items():
            # Build adjacency dictionary to find route order
            adjacency = {edge[0]: edge[1] for edge in edges}
            
            # Find starting node (try to find a node that's not a destination)
            destinations = set(edge[1] for edge in edges)
            sources = set(edge[0] for edge in edges)
            start_candidates = sources - destinations
            
            if start_candidates:
                start_node = min(start_candidates)
            else:
                # If it's a cycle, start with the smallest node
                start_node = min(sources)
            
            # Build ordered path
            ordered_edges = []
            current_node = start_node
            visited_edges = set()
            
            while current_node in adjacency and (current_node, adjacency[current_node]) not in visited_edges:
                next_node = adjacency[current_node]
                ordered_edges.append((current_node, next_node))
                visited_edges.add((current_node, next_node))
                current_node = next_node
            
            # Add any remaining edges (shouldn't happen in well-formed routes)
            for edge in edges:
                if edge not in visited_edges:
                    ordered_edges.append(edge)
            
            ordered_routes[(period, vehicle)] = ordered_edges
        
        return ordered_routes

    def solution_to_single_csv_with_coordinates(solution_tuples, c_matrix, dist_matrix, coordinates,
                                          model_name, instance_name, experiment_date=None, base_path="routes"):
        """
        Store all routes with coordinates in a single CSV file
        """
        
        if experiment_date is None:
            experiment_date = datetime.now().strftime("%Y%m%d")
        if VARIABLE_COST==True:
            costtype = "variable_cost"
        else:
            costtype = "fixed_cost"
        
        # Use absolute path and ensure directory creation works
        base_path = os.path.abspath(base_path)
        folder_path = os.path.join(base_path, f"{model_name}_{costtype}_{instance_type_id}_{experiment_date}")
        
        # Create directory with more robust error handling
        try:
            os.makedirs(folder_path, exist_ok=True)
            print(f"Created directory: {folder_path}")
        except Exception as e:
            print(f"Error creating directory {folder_path}: {e}")
            # Fallback to current directory
            folder_path = os.getcwd()
            print(f"Using current directory instead: {folder_path}")
        
        # --suffix is appended only when non-empty.
        _suffix_part = f"_{suffix}" if suffix else ""
        _qf_part = f"_qf{q_factor}" if q_factor != 1.0 else ""
        filename = f"{instance_name}_{costtype}_rg{recourse_gamma}_f{fixed_own}_fc{fixed_crowd}_vc{variable_crowd_factor}_ri{r_payment}{_qf_part}{_suffix_part}_sol.csv"
        filepath = os.path.join(folder_path, filename)
        
                
        # Collect all nodes used across all routes
        all_nodes_in_routes = set()
        routes = parse_solution_to_routes(solution_tuples)
        
        # Write route data
        with open(filepath, 'w') as f:
            # Write header
            f.write("node1,node2,stoch_distance,distance,period,vehicle,sequence_order\n")
            
            # Write all route edges
            for (period, vehicle), route_edges in routes.items():
                for sequence_order, (node1, node2) in enumerate(route_edges, 1):
                    edge_dist1 = c_matrix[node1, node2, vehicle] if hasattr(c_matrix, '__getitem__') else c_matrix(node1, node2, vehicle)
                    edge_dist2 = dist_matrix[node1, node2] if hasattr(dist_matrix, '__getitem__') else dist_matrix(node1, node2)
                    
                    all_nodes_in_routes.add(node1)
                    all_nodes_in_routes.add(node2)
                    
                    f.write(f"{node1},{node2},{edge_dist1},{edge_dist2},{period},{vehicle},{sequence_order}\n")
            
            # Write separator
            f.write("\n# NODE COORDINATES\n")
            f.write("node_id,x_coordinate,y_coordinate\n")
            
            # Write coordinates for all nodes used in any route
            for node_id in sorted(all_nodes_in_routes):
                if node_id in coordinates:
                    x, y = coordinates[node_id]
                    f.write(f"{node_id},{x},{y}\n")
        
        print(f"Stored all routes in single file: {filepath}")
        print(f"  - {len(routes)} routes total")
        print(f"  - Routes: {[f't{p}_k{v}' for (p, v) in routes.keys()]}")
        
        return filepath
            
    error = ""
    used_vehicles = set()
    prod_quantity = set()
    cost_values = []
    costs_vars = [fixed_production_costs,variable_production_costs,inventory_holding_costs,routing_costs]
    if m.status==2 or m.SolCount>0:
        for var in costs_vars:
            print(var.getValue())
            cost_values.append(var.getValue())
        
        for iter2 in range(1):
                m.setParam(GRB.Param.SolutionNumber, iter2)
                print('%g ' % m.PoolObjVal, end='\n')
                for v in m.getVars():
                     if v.xn > 1e-5 or v.xn<-0.5:
                           #print ('%s %g' % (v.varName, v.xn))
                           print ('%s %g' % (v.varName, v.xn))
                print("\n")
        print("\n")
        solution = [e for e in var_x if var_x[e].x>0.5]
        files = solution_to_single_csv_with_coordinates(solution, c, dist, coordinates, m.ModelName,file_path.split("/")[-1].strip(".dat"))
        for t in periods:
            for k in vehicles:
                x_arcs = [(e[0],e[1]) for e in var_x if var_x[e].x>0.5 if e[2]==t and e[3]==k]
                q_arcs = [e for e in var_q if var_q[e].x>0.5 if e[1]==t and e[2]==k]
                z_arcs = [e[0] for e in var_z if var_z[e].x>0.5 if e[1]==t and e[2]==k]
                load = sum(var_q[e].x for e in q_arcs if e[0] in z_arcs)
                if len(x_arcs)>0:
                        print(t,k, check_tour_capacity(x_arcs))
                        used_vehicles.add((t,k,load))
                
                if k>0:
                    # POST-SOLVE CHECK ONLY (no model logic). For k in
                    # homo_k, index k is an AGGREGATED fleet of homo_k[k]
                    # identical vehicles, not a single vehicle: the model
                    # enforces the per-trip capacity homo_cap[k] via the
                    # flow constraints f[i,j,t,k] <= homo_cap[k]*x[i,j,t,k],
                    # with at most homo_k[k] trips (var_k[t,k] <= homo_k[k]).
                    # So the correct bound on total load for such an index
                    # is homo_k[k]*homo_cap[k].
                    if k in homo_k:
                        cap_k = homo_cap[k] * homo_k[k]
                    else:
                        cap_k = Q_ind
                    if load>cap_k:
                        error += f"error in vehicle quantity for vehicle {k} and period {t} with load {load}>{cap_k}; "
                        print(f"error in vehicle quantity for vehicle {k} and period {t} with load {load}>{cap_k}")
                        print(q_arcs)
    else:
        for var in costs_vars:
            cost_values.append(-1)
    if plot:
           # POST-SOLVE ONLY; a plotting error must never cost the result CSV.
           try:
               inst = os.path.basename(file_path).replace(".dat", "")
               plot_solution_routes(
                   solution, coordinates, dist,
                   title=f"{setting_name}  {inst}  obj={m.ObjVal:.1f}",
                   out=os.path.splitext(files)[0] + ".png",
                   loads={(t, k): load for t, k, load in used_vehicles})
           except Exception as e:
               print(f"WARNING: route plot failed: {e}")
    obj = None
    try:
        obj = m.ObjVal
    except:
        obj = None
        
    for i in range(3):
        cost_values.append(-1)
    model_runtime = m.Runtime
    if MIPstart==True:
        model_runtime += construction_runtime
    cost_labels = ["fixed_prod_cost","variable_prod_cost","inv_hold_cost","routing_cost","recourse_cost","unused_routing_cost","expected_cost_diff"]
    # Separated-cut counts, callback invocations, and Gurobi's own
    # node/simplex counters, appended after the cost columns.
    cut_labels = ["cuts_mipsol","cuts_mipnode","cuts_total",
                  "cb_calls_mipsol","cb_calls_mipnode",
                  "node_count","simplex_iters"]
    n_cuts_mipsol = getattr(m, "_n_cuts_mipsol", 0)
    n_cuts_mipnode = getattr(m, "_n_cuts_mipnode", 0)
    try:
        node_count = m.NodeCount
    except Exception:
        node_count = -1
    try:
        simplex_iters = m.IterCount
    except Exception:
        simplex_iters = -1
    cut_values = [n_cuts_mipsol, n_cuts_mipnode, n_cuts_mipsol + n_cuts_mipnode,
                  getattr(m, "_n_cb_mipsol", 0), getattr(m, "_n_cb_mipnode", 0),
                  node_count, simplex_iters]
    print(f"Cuts separated: {n_cuts_mipsol} from MIPSOL, "
          f"{n_cuts_mipnode} from MIPNODE, "
          f"{n_cuts_mipsol + n_cuts_mipnode} total; "
          f"nodes explored: {node_count}")
    if VARIABLE_COST==True:
        results.append([file_path.split("/")[-1].strip(".dat"),m.ModelName,gurobi_status_dict[m.status],obj,m.ObjBound, m.MIPGap, model_runtime,sorted(used_vehicles),Q,error,recourse_gamma,variable_crowd_factor,fixed_own,fixed_crowd,r_payment, BINOM, binom_p]+cost_values+cut_values)
        df = pd.DataFrame(results, columns=["instance","Model","status","ObjVal","ObjBound","Gap","runtime","period_vehicle","Q","error","recourse_gamma","variable_crowd_factor","fixed_own","fixed_crowd","r_payment","binom_dist","binom_p"]+cost_labels+cut_labels)
    else:
        results.append([file_path.split("/")[-1].strip(".dat"),m.ModelName,gurobi_status_dict[m.status],obj,m.ObjBound, m.MIPGap, model_runtime,sorted(used_vehicles),Q,error,recourse_gamma]+cost_values+cut_values)
        df = pd.DataFrame(results, columns=["instance","Model","status","ObjVal","ObjBound","Gap","runtime","period_vehicle","Q","error","recoursegamma"]+cost_labels+cut_labels)
    # Each instance writes its own result CSV, so parallel processes never
    # overwrite each other. Keyed by instance/setting/suffix/root via
    # build_result_csv_path(). Concatenate these files for one combined table.
    os.makedirs("results", exist_ok=True)
    result_csv_path = build_result_csv_path(
        file_path, setting_name, setting, suffix=suffix,
        calc_root=setting["calc_root"], mipstart=setting["MIPstart"])
    df.to_csv(result_csv_path)
    #df.to_csv("results/model4_test_crowd_routes_2cap.csv")
    env.close()
    print(Q,Q2)
    print(f"Result written to {result_csv_path}")

    return results


# ---------------------------------------------------------------------------
# Driver: solve ONE (instance, setting) combination per invocation.
#
# This script takes a single --instance path. To run many instances,
# launch several processes in parallel (e.g. with GNU Parallel).
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Solve one (instance, setting) MVPRP combination.")
    parser.add_argument("--instance", type=str, default=None,
                        help="Path to a single .dat instance file to solve. "
                             "Required unless --count-remaining is given.")
    parser.add_argument("--setting", type=str, default=None,
                        choices=sorted(SETTINGS.keys()),
                        help="Named setting from the SETTINGS dict. "
                             "Required unless --count-remaining is given.")
    parser.add_argument("--suffix", type=str, default="",
                        help="Extra tag appended to output filenames "
                             "(results AND routes). Empty by default, in "
                             "which case output names are unchanged.")
    parser.add_argument("--calc-root", action="store_true",
                        help="Solve the root node only (NodeLimit=1). Root "
                             "results go to their own files so they never "
                             "overwrite full-tree results.")
    parser.add_argument("--no-mipstart", action="store_true",
                        help="Disable the construction-procedure warm start "
                             "(MIPstart=False). Results get a _nows tag.")
    parser.add_argument("--count-remaining", type=str, default=None,
                        metavar="MANIFEST_FILE",
                        help="Read a manifest file (lines of "
                             "'setting|instance_path'), print the number of "
                             "lines whose result CSV does NOT yet exist "
                             "(honouring --suffix / --calc-root), then exit. "
                             "Used by the driver to decide whether more work "
                             "remains.")
    parser.add_argument("--plot", action="store_true",
                        help="Also save a PNG of the routes next to the "
                             "routes CSV.")
    args = parser.parse_args()

    if args.count_remaining:
        remaining = 0
        with open(args.count_remaining) as manifest_f:
            for line in manifest_f:
                line = line.strip()
                if not line:
                    continue
                setting_name, instance_path = line.split("|", 1)
                if setting_name not in SETTINGS:
                    # stderr, NOT stdout: the sweep script parses this
                    # command's stdout as a bare integer and validates it
                    # against ^[0-9]+$, so anything else printed here would
                    # be misread as a broken environment.
                    print(f"WARNING: unknown setting '{setting_name}' in "
                          f"manifest line, skipping: {line}",
                          file=sys.stderr)
                    continue
                path = build_result_csv_path(
                    instance_path, setting_name, SETTINGS[setting_name],
                    suffix=args.suffix, calc_root=args.calc_root,
                    mipstart=(SETTINGS[setting_name]["MIPstart"]
                              and not args.no_mipstart))
                if not os.path.exists(path):
                    remaining += 1
        print(remaining)
        raise SystemExit(0)

    if args.instance is None or args.setting is None:
        parser.error("--instance and --setting are both required "
                     "(unless --count-remaining is given).")

    if not os.path.isfile(args.instance):
        raise FileNotFoundError(f"Instance file not found: {args.instance}")

    # Copy the preset so --calc-root never mutates the module-level dict.
    setting = dict(SETTINGS[args.setting])
    if args.calc_root:
        setting["calc_root"] = True
    if args.no_mipstart:
        setting["MIPstart"] = False

    result_csv_path = build_result_csv_path(
        args.instance, args.setting, setting,
        suffix=args.suffix, calc_root=setting["calc_root"],
        mipstart=setting["MIPstart"])

    if os.path.exists(result_csv_path):
        print(f"Already solved: instance={os.path.basename(args.instance)}, "
              f"setting={args.setting}"
              f"{', root' if setting['calc_root'] else ''}"
              f"{(', suffix=' + args.suffix) if args.suffix else ''} "
              f"-> {result_csv_path} (skipping)")
    else:
        run_model2(args.instance, setting, results=[],
                   setting_name=args.setting, suffix=args.suffix,
                   plot=args.plot)