#!/usr/bin/env python3
"""
Visualization script for BIOA algorithm behavior.

This script creates visualizations to understand how the
BIOA algorithm works, including:
- Step-by-step hunt update demonstration
- Population evolution over iterations
- Exploration vs exploitation analysis
"""

import sys
from pathlib import Path
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import matplotlib.patches as mpatches

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config.settings import load_config
from src.data.loader import load_cities, select_cities
from src.data.distance import compute_distance_matrix
from src.algorithm.operators import hunt_update
from src.algorithm.population import initialize_population, get_population_diversity
from src.evaluation.fitness import calculate_tour_distance


def visualize_hunt_update_step():
    """
    Visualize a single hunt_update operation step by step.
    """
    print("\n" + "=" * 60)
    print("Hunt Update Mechanism Visualization")
    print("=" * 60)
    
    leader = [0, 1, 2, 3, 4, 5, 6, 7]
    follower = [3, 7, 1, 5, 0, 2, 6, 4]
    
    print("\nInitial State:")
    print(f"Leader:   {leader}")
    print(f"Follower: {follower}")
    
    random.seed(42)
    
    new_follower = follower.copy()
    swaps = []
    
    print("\nStep-by-step hunt_update (swap_probability = 0.3):")
    print("-" * 50)
    
    for i in range(len(new_follower)):
        r = random.random()
        if r < 0.3:
            leader_city = leader[i]
            follower_pos = new_follower.index(leader_city)
            
            if follower_pos != i:
                print(f"Position {i}: Leader has city {leader_city}")
                print(f"  → Found city {leader_city} at position {follower_pos} in follower")
                print(f"  → Swapping positions {i} and {follower_pos}")
                print(f"  → Before: {new_follower}")
                
                new_follower[i], new_follower[follower_pos] = new_follower[follower_pos], new_follower[i]
                swaps.append((i, follower_pos, leader_city))
                
                print(f"  → After:  {new_follower}")
                print()
    
    print("-" * 50)
    print(f"Final Follower: {new_follower}")
    print(f"Total swaps: {len(swaps)}")
    
    alignment = sum(1 for a, b in zip(new_follower, leader) if a == b)
    print(f"Alignment with leader: {alignment}/{len(leader)} positions")
    
    return leader, follower, new_follower, swaps


def plot_population_evolution(save_dir: Path):
    """
    Plot how the population evolves over iterations.
    """
    print("\n" + "=" * 60)
    print("Population Evolution Analysis")
    print("=" * 60)
    
    config = load_config("config.yaml")
    all_cities = load_cities(config.data.cities_file)
    cities = select_cities(all_cities, config.data.selected_cities)
    distance_matrix = compute_distance_matrix(cities)
    
    num_cities = len(cities)
    num_agents = 20
    max_iterations = 200
    swap_probability = 0.2
    
    random.seed(42)
    np.random.seed(42)
    
    population = initialize_population(num_cities, num_agents, seed=42)
    fitness_values = [calculate_tour_distance(t, distance_matrix) for t in population]
    
    history = {
        "best": [],
        "worst": [],
        "mean": [],
        "diversity": []
    }
    
    for iteration in range(max_iterations):
        best_idx = np.argmin(fitness_values)
        leader = population[best_idx]
        
        for i in range(num_agents):
            if i == best_idx:
                continue
            
            new_tour = hunt_update(population[i], leader, swap_probability)
            new_fitness = calculate_tour_distance(new_tour, distance_matrix)
            
            if new_fitness < fitness_values[i]:
                population[i] = new_tour
                fitness_values[i] = new_fitness
        
        history["best"].append(min(fitness_values))
        history["worst"].append(max(fitness_values))
        history["mean"].append(np.mean(fitness_values))
        history["diversity"].append(get_population_diversity(population))
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    iterations = range(max_iterations)
    ax1.fill_between(iterations, history["best"], history["worst"], alpha=0.3, label="Range")
    ax1.plot(iterations, history["best"], 'g-', linewidth=2, label="Best")
    ax1.plot(iterations, history["mean"], 'b--', linewidth=1.5, label="Mean")
    ax1.plot(iterations, history["worst"], 'r-', linewidth=1, alpha=0.7, label="Worst")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Tour Distance (km)")
    ax1.set_title("Population Fitness Evolution")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    ax2.plot(iterations, history["diversity"], 'purple', linewidth=2)
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Population Diversity")
    ax2.set_title("Diversity Over Time")
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[1, 0]
    gap = np.array(history["worst"]) - np.array(history["best"])
    ax3.plot(iterations, gap, 'orange', linewidth=2)
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("Best-Worst Gap (km)")
    ax3.set_title("Population Convergence (Gap)")
    ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    improvement = [(history["best"][0] - history["best"][i]) / history["best"][0] * 100 
                   for i in range(max_iterations)]
    ax4.plot(iterations, improvement, 'green', linewidth=2)
    ax4.set_xlabel("Iteration")
    ax4.set_ylabel("Improvement (%)")
    ax4.set_title("Cumulative Improvement from Initial")
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_dir / "population_evolution.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Population evolution plot saved to: {save_dir / 'population_evolution.png'}")
    
    return history


def plot_exploration_exploitation(save_dir: Path):
    """
    Analyze exploration vs exploitation balance.
    """
    print("\n" + "=" * 60)
    print("Exploration vs Exploitation Analysis")
    print("=" * 60)
    
    config = load_config("config.yaml")
    all_cities = load_cities(config.data.cities_file)
    cities = select_cities(all_cities, config.data.selected_cities)
    distance_matrix = compute_distance_matrix(cities)
    
    swap_probs = [0.1, 0.2, 0.3, 0.5]
    results = {}
    
    for sp in swap_probs:
        random.seed(42)
        np.random.seed(42)
        
        population = initialize_population(len(cities), 20, seed=42)
        fitness_values = [calculate_tour_distance(t, distance_matrix) for t in population]
        
        history = {"best": [], "diversity": []}
        
        for _ in range(200):
            best_idx = np.argmin(fitness_values)
            leader = population[best_idx]
            
            for i in range(20):
                if i == best_idx:
                    continue
                new_tour = hunt_update(population[i], leader, sp)
                new_fitness = calculate_tour_distance(new_tour, distance_matrix)
                if new_fitness < fitness_values[i]:
                    population[i] = new_tour
                    fitness_values[i] = new_fitness
            
            history["best"].append(min(fitness_values))
            history["diversity"].append(get_population_diversity(population))
        
        results[sp] = history
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1 = axes[0]
    for sp, hist in results.items():
        ax1.plot(hist["best"], label=f"swap_prob={sp}")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Best Distance (km)")
    ax1.set_title("Convergence by Swap Probability")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    for sp, hist in results.items():
        ax2.plot(hist["diversity"], label=f"swap_prob={sp}")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Population Diversity")
    ax2.set_title("Diversity by Swap Probability")
    ax2.legend()
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_dir / "exploration_exploitation.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Exploration/exploitation plot saved to: {save_dir / 'exploration_exploitation.png'}")
    
    print("\nAnalysis:")
    print("-" * 50)
    for sp, hist in results.items():
        final_best = hist["best"][-1]
        final_diversity = hist["diversity"][-1]
        convergence_iter = next((i for i, d in enumerate(hist["diversity"]) if d < 0.1), 200)
        print(f"swap_prob={sp}: Final={final_best:.2f}km, Diversity={final_diversity:.3f}, Converged@iter={convergence_iter}")


def create_algorithm_flowchart(save_dir: Path):
    """
    Create a visual flowchart of the BIOA algorithm.
    """
    fig, ax = plt.subplots(figsize=(12, 14))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis('off')
    
    def draw_box(x, y, w, h, text, color='lightblue'):
        rect = plt.Rectangle((x - w/2, y - h/2), w, h, 
                             facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold')
    
    def draw_diamond(x, y, size, text, color='lightyellow'):
        diamond = plt.Polygon([(x, y + size), (x + size, y), (x, y - size), (x - size, y)],
                             facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(diamond)
        ax.text(x, y, text, ha='center', va='center', fontsize=9)
    
    def draw_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
    
    draw_box(5, 13, 3, 0.8, "START", 'lightgreen')
    draw_arrow(5, 12.6, 5, 12.2)
    
    draw_box(5, 11.5, 4, 1, "Initialize Population\n(Random Tours)", 'lightblue')
    draw_arrow(5, 11, 5, 10.2)
    
    draw_box(5, 9.5, 4, 1, "Evaluate Fitness\n(Tour Distances)", 'lightblue')
    draw_arrow(5, 9, 5, 8.2)
    
    draw_box(5, 7.5, 4, 1, "Identify Leader\n(Best Tour)", 'lightsalmon')
    draw_arrow(5, 7, 5, 6.2)
    
    draw_box(5, 5.5, 4.5, 1.2, "Hunt Update\n(Followers → Leader)", 'lightcoral')
    draw_arrow(5, 4.9, 5, 4.2)
    
    draw_box(5, 3.5, 4, 1, "Greedy Selection\n(Keep Better)", 'lightblue')
    draw_arrow(5, 3, 5, 2.2)
    
    draw_diamond(5, 1.5, 0.8, "Max\nIter?", 'lightyellow')
    
    ax.annotate('', xy=(8, 1.5), xytext=(5.8, 1.5),
               arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
    ax.text(6.9, 1.7, "No", fontsize=9)
    
    ax.plot([8, 8], [1.5, 7.5], 'k-', lw=1.5)
    ax.annotate('', xy=(7, 7.5), xytext=(8, 7.5),
               arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
    
    draw_arrow(5, 0.7, 5, 0.2)
    ax.text(4.5, 0.9, "Yes", fontsize=9)
    
    draw_box(5, -0.5, 3, 0.8, "END", 'lightgreen')
    
    ax.text(0.5, 5.5, "BIOA\nCore", fontsize=12, fontweight='bold', 
            ha='center', va='center', color='red',
            bbox=dict(boxstyle='round', facecolor='mistyrose', edgecolor='red'))
    
    plt.title("BIOA Algorithm Flowchart", fontsize=14, fontweight='bold', pad=20)
    
    save_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_dir / "algorithm_flowchart.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Algorithm flowchart saved to: {save_dir / 'algorithm_flowchart.png'}")


def main():
    """Main visualization function."""
    print("\n" + "=" * 70)
    print("  BIOA Algorithm Visualization")
    print("=" * 70)
    
    output_dir = Path("outputs/plots")
    
    visualize_hunt_update_step()
    
    plot_population_evolution(output_dir)
    
    plot_exploration_exploitation(output_dir)
    
    create_algorithm_flowchart(output_dir)
    
    print("\n" + "=" * 70)
    print("  Visualization Complete!")
    print("=" * 70)
    print(f"\nAll plots saved to: {output_dir.absolute()}")


if __name__ == "__main__":
    main()
