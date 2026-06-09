# temporal_im.py
# Influence Maximization in Temporal Networks (SocioPatterns dataset)

import argparse
import random
import math
from collections import defaultdict
import pandas as pd
import networkx as nx
import numpy as np
from tqdm import tqdm

# -------------------------------------------------------------
# 1. Load and prepare temporal graph
# -------------------------------------------------------------
def load_edgelist(path, u_col='u', v_col='v', t_col='t'):
    df = pd.read_csv(path)
    assert {u_col, v_col, t_col}.issubset(df.columns), "CSV must have columns u,v,t"
    df = df[[u_col, v_col, t_col]].dropna()
    df[t_col] = pd.to_numeric(df[t_col])
    return df

def build_snapshots(df, window_size):
    tmin = df['t'].min()
    tmax = df['t'].max()
    n_windows = int(math.ceil((tmax - tmin + 1) / window_size))
    snapshots = []
    for w in range(n_windows):
        start = tmin + w * window_size
        end = start + window_size
        slice_df = df[(df['t'] >= start) & (df['t'] < end)]
        G = nx.DiGraph()
        G.add_edges_from(zip(slice_df['u'], slice_df['v']))
        snapshots.append((start, end, G))
    return snapshots

# -------------------------------------------------------------
# 2. Diffusion model (Temporal Independent Cascade)
# -------------------------------------------------------------
def simulate_temporal_ic(snapshots, seeds, p=0.1):
    infected = set(seeds)
    infection_time = {n: 0 for n in seeds}

    for window_idx, (start, end, G) in enumerate(snapshots, start=1):
        newly_infected = set()
        for u in infected:
            if u not in G:
                continue
            for v in G.successors(u):
                if v not in infected and v not in newly_infected:
                    if random.random() < p:
                        newly_infected.add(v)
                        infection_time[v] = window_idx
        infected |= newly_infected
    return infected, infection_time

# -------------------------------------------------------------
# 3. Influence estimation and greedy seed selection
# -------------------------------------------------------------
def avg_spread(snapshots, seedset, p=0.1, sims=50):
    results = []
    for _ in range(sims):
        infected, _ = simulate_temporal_ic(snapshots, seedset, p=p)
        results.append(len(infected))
    return np.mean(results)

def greedy_selection(snapshots, k=5, p=0.1, sims=50):
    nodes = set()
    for _, _, G in snapshots:
        nodes.update(G.nodes())
    nodes = list(nodes)

    selected = []
    for _ in range(k):
        best_node, best_gain = None, -1
        baseline = avg_spread(snapshots, selected, p=p, sims=sims) if selected else 0
        for v in tqdm(nodes, desc="Selecting seed"):
            if v in selected:
                continue
            spread = avg_spread(snapshots, selected + [v], p=p, sims=sims)
            gain = spread - baseline
            if gain > best_gain:
                best_gain = gain
                best_node = v
        selected.append(best_node)
        print(f"✅ Selected node {best_node} with marginal gain {best_gain:.2f}")
    return selected

# -------------------------------------------------------------
# 4. Main execution
# -------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--edgelist", required=True, help="Path to CSV file")
    parser.add_argument("--k", type=int, default=5, help="Number of seeds")
    parser.add_argument("--window", type=float, default=400, help="Time window size")
    parser.add_argument("--p", type=float, default=0.1, help="Infection probability")
    parser.add_argument("--sims", type=int, default=50, help="Monte Carlo simulations")
    args = parser.parse_args()

    df = load_edgelist(args.edgelist)
    print(f"✅ Loaded dataset with {len(df)} temporal edges")
    snapshots = build_snapshots(df, args.window)
    print(f"🕒 Created {len(snapshots)} time windows")

    selected = greedy_selection(snapshots, k=args.k, p=args.p, sims=args.sims)
    print("\n🎯 Top influential nodes:", selected)

if __name__ == "__main__":
    main()
