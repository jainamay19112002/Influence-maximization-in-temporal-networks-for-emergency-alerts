
# compare_diffusion.py
# Compare diffusion between random and greedy seed selection
# for the SocioPatterns High School Temporal Network

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import random, math
from tqdm import tqdm
import numpy as np

# ==========================================================
# 1. Load and prepare temporal snapshots
# ==========================================================
def load_edgelist(path):
    df = pd.read_csv(path)
    assert {'u', 'v', 't'}.issubset(df.columns), "CSV must have columns u,v,t"
    return df

def build_snapshots(df, window_size):
    """Split the temporal edge list into time-windowed snapshots"""
    tmin, tmax = df['t'].min(), df['t'].max()
    n_windows = int(math.ceil((tmax - tmin + 1) / window_size))
    snapshots = []
    for w in range(n_windows):
        start, end = tmin + w * window_size, tmin + (w + 1) * window_size
        slice_df = df[(df['t'] >= start) & (df['t'] < end)]
        G = nx.DiGraph()
        G.add_edges_from(zip(slice_df['u'], slice_df['v']))
        snapshots.append(G)
    return snapshots

# ==========================================================
# 2. Temporal Independent Cascade model
# ==========================================================
def simulate_temporal_ic(snapshots, seeds, p=0.1):
    """Simulate diffusion over time and return list of infection counts per time window"""
    infected = set(seeds)
    timeline = [len(infected)]
    for G in snapshots:
        newly = set()
        for u in infected:
            if u not in G: 
                continue
            for v in G.successors(u):
                if v not in infected and random.random() < p:
                    newly.add(v)
        infected |= newly
        timeline.append(len(infected))
    return timeline

# ==========================================================
# 3. Influence estimation and greedy selection
# ==========================================================
def avg_spread(snapshots, seedset, p=0.1, sims=20):
    """Monte Carlo average of final infection size for a given seedset"""
    results = []
    for _ in range(sims):
        final_infected = simulate_temporal_ic(snapshots, seedset, p)[-1]
        results.append(final_infected)
    return np.mean(results)

def greedy_selection(snapshots, k=5, p=0.1, sims=20):
    """Greedy seed selection algorithm"""
    nodes = set()
    for G in snapshots:
        nodes.update(G.nodes())
    nodes = list(nodes)

    selected = []
    for _ in range(k):
        best, best_gain = None, -1
        base = avg_spread(snapshots, selected, p, sims) if selected else 0
        for v in tqdm(nodes, desc=f"Greedy step {len(selected)+1}/{k}"):
            if v in selected: 
                continue
            spread = avg_spread(snapshots, selected + [v], p, sims)
            gain = spread - base
            if gain > best_gain:
                best, best_gain = v, gain
        selected.append(best)
        print(f"✅ Selected {best} (marginal gain = {best_gain:.2f})")
    return selected

# ==========================================================
# 4. Main execution and visualization
# ==========================================================
def main():
    FILE = "highschool_contacts.csv"   # preprocessed dataset
    WINDOW = 400                       # seconds per snapshot
    P = 0.1                            # infection probability
    K = 5                              # number of seeds

    print("📂 Loading dataset...")
    df = load_edgelist(FILE)
    snapshots = build_snapshots(df, WINDOW)
    print(f"🕒 Created {len(snapshots)} snapshots")

    # Collect all unique nodes
    all_nodes = set()
    for G in snapshots:
        all_nodes.update(G.nodes())
    all_nodes = list(all_nodes)

    # --- Random baseline seeds ---
    random_seeds = random.sample(all_nodes, K)
    print("🎲 Random seeds:", random_seeds)

    # --- Greedy-selected seeds ---
    greedy_seeds = greedy_selection(snapshots, k=K, p=P, sims=15)
    print("🧠 Greedy seeds:", greedy_seeds)

    # --- Simulate diffusion for both sets ---
    t_random = simulate_temporal_ic(snapshots, random_seeds, P)
    t_greedy = simulate_temporal_ic(snapshots, greedy_seeds, P)

    # --- Plot comparison ---
    plt.figure(figsize=(8,5))
    plt.plot(range(len(t_random)), t_random, label="Random Seeds", linestyle='--', color='tab:blue')
    plt.plot(range(len(t_greedy)), t_greedy, label="Greedy Seeds", marker='o', color='tab:orange')
    plt.title("Diffusion Comparison: Greedy vs Random")
    plt.xlabel("Time Window")
    plt.ylabel("Cumulative Infected Nodes")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    # Save and show
    plt.savefig("comparison_plot.png", dpi=300)
    print("💾 Saved diffusion comparison plot as 'comparison_plot.png'")
    plt.show()

if __name__ == "__main__":
    main()
