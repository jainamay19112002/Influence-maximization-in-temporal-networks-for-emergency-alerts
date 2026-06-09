# visualize_diffusion.py
# Visualizing information spread in the High School temporal network

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import random
import math
from tqdm import tqdm

# ------------------ Helper functions ------------------

def load_edgelist(path):
    df = pd.read_csv(path)
    assert {'u', 'v', 't'}.issubset(df.columns), "CSV must have columns u,v,t"
    return df

def build_snapshots(df, window_size):
    tmin, tmax = df['t'].min(), df['t'].max()
    n_windows = int(math.ceil((tmax - tmin + 1) / window_size))
    snapshots = []
    for w in range(n_windows):
        start = tmin + w * window_size
        end = start + window_size
        slice_df = df[(df['t'] >= start) & (df['t'] < end)]
        G = nx.DiGraph()
        G.add_edges_from(zip(slice_df['u'], slice_df['v']))
        snapshots.append(G)
    return snapshots

def simulate_temporal_ic(snapshots, seeds, p=0.1):
    infected = set(seeds)
    timeline = [len(infected)]  # record infection count per window
    for G in snapshots:
        newly_infected = set()
        for u in infected:
            if u not in G:
                continue
            for v in G.successors(u):
                if v not in infected and random.random() < p:
                    newly_infected.add(v)
        infected |= newly_infected
        timeline.append(len(infected))
    return timeline

# ------------------ Main visualization ------------------

def main():
    # Parameters
    FILE = "highschool_contacts.csv"
    WINDOW_SIZE = 400      # seconds per snapshot
    P = 0.1                # infection probability
    K = 5                  # number of seed nodes

    # Load data
    print("Loading dataset...")
    df = load_edgelist(FILE)
    snapshots = build_snapshots(df, WINDOW_SIZE)
    print(f"Created {len(snapshots)} snapshots.")

    # Choose random seeds (for demonstration)
    all_nodes = set()
    for G in snapshots:
        all_nodes.update(G.nodes())
    seeds = random.sample(list(all_nodes), K)
    print("Random seed nodes:", seeds)

    # Simulate diffusion
    timeline = simulate_temporal_ic(snapshots, seeds, p=P)

    # Plot
    plt.figure(figsize=(8,5))
    plt.plot(range(len(timeline)), timeline, marker='o')
    plt.title("Temporal Diffusion Spread over Time")
    plt.xlabel("Time Window Index")
    plt.ylabel("Cumulative Infected Nodes")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
