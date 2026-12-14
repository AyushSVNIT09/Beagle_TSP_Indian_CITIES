#!/usr/bin/env python3
"""
Analysis script for BIOA-TSP results.

This script provides comprehensive analysis including:
- Before vs After route comparison
- Performance metrics
- Statistical analysis across multiple runs
- Comparison with baseline algorithms
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Dict
import random

import numpy as np
import matplotlib.pyplot as plt

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config.settings import load_config
from src.data.loader import load_cities, select_cities, City
from src.data.distance import compute_distance_matrix, get_nearest_neighbor_tour
from src.algorithm.bioa import BIOA
from src.algorithm.population import initialize_population
from src.evaluation.fitness import calculate_tour_distance
from src.visualization.convergence import plot_convergence_comparison
from src.visualization.route_map import create_comparison_map


def run_multiple_trials(
    distance_matrix: np.ndarray,
    num_trials: int = 10,
    num_agents: int = 20,
    max_iterations: int = 200,
    swap_probability: float = 0.2
) -> Dict:
    """
    Run BIOA multiple times to gather statistics.
    
    Args:
        distance_matrix: Precomputed distance matrix
        num_trials: Number of independent runs
        num_agents: Population size
        max_iterations: Iterations per run
        swap_probability: Swap probability
        
    Returns:
        Dictionary with statistics
    """
    results = {
        "distances": [],
        "times": [],
        "convergence_histories": [],
        "best_tours": []
    }
    
    print(f"\nRunning {num_trials} independent trials...")
    print("-" * 50)
    
    for trial in range(num_trials):
        seed = trial * 100 + 42
        
        bioa = BIOA(
            distance_matrix=distance_matrix,
            num_agents=num_agents,
            max_iterations=max_iterations,
            swap_probability=swap_probability,
            random_seed=seed
        )
        
        start_time = time.time()
        best_tour, best_distance, history = bioa.optimize(verbose=False)
        elapsed = time.time() - start_time
        
        results["distances"].append(best_distance)
        results["times"].append(elapsed)
        results["convergence_histories"].append(history)
        results["best_tours"].append(best_tour)
        
        print(f"Trial {trial + 1:2d}: Distance = {best_distance:.2f} km, Time = {elapsed:.4f}s")
    
    distances = np.array(results["distances"])
    times = np.array(results["times"])
    
    results["statistics"] = {
        "best_distance": float(np.min(distances)),
        "worst_distance": float(np.max(distances)),
        "mean_distance": float(np.mean(distances)),
        "std_distance": float(np.std(distances)),
        "median_distance": float(np.median(distances)),
        "mean_time": float(np.mean(times)),
        "std_time": float(np.std(times)),
        "best_trial_idx": int(np.argmin(distances))
    }
    
    print("-" * 50)
    print(f"Best:   {results['statistics']['best_distance']:.2f} km")
    print(f"Worst:  {results['statistics']['worst_distance']:.2f} km")
    print(f"Mean:   {results['statistics']['mean_distance']:.2f} ± {results['statistics']['std_distance']:.2f} km")
    print(f"Median: {results['statistics']['median_distance']:.2f} km")
    print(f"Avg Time: {results['statistics']['mean_time']:.4f}s")
    
    return results


def compare_with_baselines(
    distance_matrix: np.ndarray,
    num_cities: int,
    bioa_result: float
) -> Dict:
    """
    Compare BIOA with baseline methods.
    
    Args:
        distance_matrix: Precomputed distance matrix
        num_cities: Number of cities
        bioa_result: Best BIOA distance
        
    Returns:
        Comparison dictionary
    """
    print("\n" + "=" * 60)
    print("Comparison with Baseline Methods")
    print("=" * 60)
    
    random.seed(42)
    random_tours = [list(range(num_cities)) for _ in range(100)]
    for tour in random_tours:
        random.shuffle(tour)
    random_distances = [calculate_tour_distance(t, distance_matrix) for t in random_tours]
    random_best = min(random_distances)
    random_mean = np.mean(random_distances)
    
    nn_tour = get_nearest_neighbor_tour(distance_matrix, start=0)
    nn_distance = calculate_tour_distance(nn_tour, distance_matrix)
    
    best_nn = nn_distance
    for start in range(num_cities):
        tour = get_nearest_neighbor_tour(distance_matrix, start)
        dist = calculate_tour_distance(tour, distance_matrix)
        if dist < best_nn:
            best_nn = dist
    
    comparison = {
        "random_search": {
            "best": random_best,
            "mean": random_mean,
            "trials": 100
        },
        "nearest_neighbor": {
            "distance": nn_distance,
            "best_start": best_nn
        },
        "bioa": {
            "distance": bioa_result
        }
    }
    
    print(f"\n{'Method':<25} {'Distance (km)':<15} {'vs BIOA':<15}")
    print("-" * 55)
    print(f"{'Random Search (best/100)':<25} {random_best:<15.2f} {((random_best - bioa_result) / bioa_result * 100):+.2f}%")
    print(f"{'Random Search (mean)':<25} {random_mean:<15.2f} {((random_mean - bioa_result) / bioa_result * 100):+.2f}%")
    print(f"{'Nearest Neighbor':<25} {nn_distance:<15.2f} {((nn_distance - bioa_result) / bioa_result * 100):+.2f}%")
    print(f"{'NN (best start)':<25} {best_nn:<15.2f} {((best_nn - bioa_result) / bioa_result * 100):+.2f}%")
    print(f"{'BIOA':<25} {bioa_result:<15.2f} {'(baseline)':<15}")
    
    return comparison


def plot_statistical_analysis(results: Dict, save_dir: Path) -> None:
    """
    Create statistical analysis plots.
    
    Args:
        results: Results from multiple trials
        save_dir: Directory to save plots
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    ax1.hist(results["distances"], bins=10, edgecolor='black', alpha=0.7)
    ax1.axvline(results["statistics"]["mean_distance"], color='red', 
                linestyle='--', label=f'Mean: {results["statistics"]["mean_distance"]:.2f}')
    ax1.axvline(results["statistics"]["best_distance"], color='green',
                linestyle='--', label=f'Best: {results["statistics"]["best_distance"]:.2f}')
    ax1.set_xlabel('Tour Distance (km)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Final Distances')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    ax2.boxplot(results["distances"])
    ax2.set_ylabel('Tour Distance (km)')
    ax2.set_title('Distance Distribution (Box Plot)')
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[1, 0]
    for i, history in enumerate(results["convergence_histories"]):
        alpha = 0.3 if i != results["statistics"]["best_trial_idx"] else 1.0
        linewidth = 1 if i != results["statistics"]["best_trial_idx"] else 2
        ax3.plot(history, alpha=alpha, linewidth=linewidth)
    ax3.set_xlabel('Iteration')
    ax3.set_ylabel('Best Distance (km)')
    ax3.set_title('Convergence Curves (All Trials)')
    ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    trials = range(1, len(results["distances"]) + 1)
    ax4.bar(trials, results["distances"], alpha=0.7)
    ax4.axhline(results["statistics"]["mean_distance"], color='red',
                linestyle='--', label='Mean')
    ax4.set_xlabel('Trial')
    ax4.set_ylabel('Tour Distance (km)')
    ax4.set_title('Distance by Trial')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / "statistical_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Statistical analysis plot saved to: {save_dir / 'statistical_analysis.png'}")


def plot_parameter_sensitivity(
    distance_matrix: np.ndarray,
    save_dir: Path
) -> Dict:
    """
    Analyze sensitivity to swap_probability parameter.
    
    Args:
        distance_matrix: Precomputed distance matrix
        save_dir: Directory to save plots
        
    Returns:
        Sensitivity analysis results
    """
    print("\n" + "=" * 60)
    print("Parameter Sensitivity Analysis (Swap Probability)")
    print("=" * 60)
    
    swap_probs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    results = {sp: [] for sp in swap_probs}
    
    for sp in swap_probs:
        for seed in range(5):
            bioa = BIOA(
                distance_matrix=distance_matrix,
                num_agents=20,
                max_iterations=100,
                swap_probability=sp,
                random_seed=seed * 100
            )
            _, distance, _ = bioa.optimize(verbose=False)
            results[sp].append(distance)
    
    means = [np.mean(results[sp]) for sp in swap_probs]
    stds = [np.std(results[sp]) for sp in swap_probs]
    
    print(f"\n{'Swap Prob':<12} {'Mean (km)':<15} {'Std (km)':<15}")
    print("-" * 42)
    for sp, mean, std in zip(swap_probs, means, stds):
        print(f"{sp:<12.2f} {mean:<15.2f} {std:<15.2f}")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(swap_probs, means, yerr=stds, marker='o', capsize=5, 
                linewidth=2, markersize=8)
    ax.set_xlabel('Swap Probability', fontsize=12)
    ax.set_ylabel('Mean Tour Distance (km)', fontsize=12)
    ax.set_title('Parameter Sensitivity: Swap Probability', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    best_idx = np.argmin(means)
    ax.annotate(f'Best: {swap_probs[best_idx]}',
                xy=(swap_probs[best_idx], means[best_idx]),
                xytext=(swap_probs[best_idx] + 0.05, means[best_idx] + 50),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=10, color='red')
    
    plt.tight_layout()
    save_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_dir / "parameter_sensitivity.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nParameter sensitivity plot saved to: {save_dir / 'parameter_sensitivity.png'}")
    
    return {"swap_probabilities": swap_probs, "means": means, "stds": stds}


def generate_performance_report(
    cities: List[City],
    distance_matrix: np.ndarray,
    trial_results: Dict,
    comparison: Dict,
    save_path: Path
) -> None:
    """
    Generate a comprehensive performance report.
    
    Args:
        cities: List of cities
        distance_matrix: Distance matrix
        trial_results: Results from multiple trials
        comparison: Baseline comparison results
        save_path: Path to save report
    """
    report = []
    report.append("=" * 70)
    report.append("BIOA-TSP PERFORMANCE REPORT")
    report.append("Beagle-Inspired Optimization Algorithm for TSP")
    report.append("=" * 70)
    report.append("")
    
    report.append("PROBLEM INSTANCE")
    report.append("-" * 40)
    report.append(f"Number of cities: {len(cities)}")
    report.append(f"Cities: {', '.join(c.name for c in cities)}")
    report.append("")
    
    report.append("ALGORITHM PARAMETERS")
    report.append("-" * 40)
    report.append("Number of agents: 20")
    report.append("Max iterations: 200")
    report.append("Swap probability: 0.2")
    report.append("")
    
    report.append("STATISTICAL RESULTS (10 trials)")
    report.append("-" * 40)
    stats = trial_results["statistics"]
    report.append(f"Best distance:   {stats['best_distance']:.2f} km")
    report.append(f"Worst distance:  {stats['worst_distance']:.2f} km")
    report.append(f"Mean distance:   {stats['mean_distance']:.2f} ± {stats['std_distance']:.2f} km")
    report.append(f"Median distance: {stats['median_distance']:.2f} km")
    report.append(f"Mean runtime:    {stats['mean_time']:.4f} ± {stats['std_time']:.4f} seconds")
    report.append("")
    
    report.append("COMPARISON WITH BASELINES")
    report.append("-" * 40)
    bioa_dist = stats['best_distance']
    random_best = comparison['random_search']['best']
    nn_dist = comparison['nearest_neighbor']['distance']
    
    report.append(f"Random Search (best/100): {random_best:.2f} km ({((random_best - bioa_dist) / bioa_dist * 100):+.2f}% vs BIOA)")
    report.append(f"Nearest Neighbor:         {nn_dist:.2f} km ({((nn_dist - bioa_dist) / bioa_dist * 100):+.2f}% vs BIOA)")
    report.append(f"BIOA:                     {bioa_dist:.2f} km (baseline)")
    report.append("")
    
    report.append("BEST TOUR FOUND")
    report.append("-" * 40)
    best_idx = stats['best_trial_idx']
    best_tour = trial_results['best_tours'][best_idx]
    tour_names = [cities[i].name for i in best_tour]
    report.append(f"Route: {' → '.join(tour_names)} → {tour_names[0]}")
    report.append("")
    
    report.append("=" * 70)
    
    report_text = "\n".join(report)
    print("\n" + report_text)
    
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        f.write(report_text)
    print(f"\nReport saved to: {save_path}")


def main():
    """Main analysis function."""
    parser = argparse.ArgumentParser(description="BIOA-TSP Analysis")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--trials", type=int, default=10, help="Number of trials")
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("  BIOA-TSP: Comprehensive Analysis")
    print("=" * 70)
    
    config = load_config(args.config)
    
    all_cities = load_cities(config.data.cities_file)
    cities = select_cities(all_cities, config.data.selected_cities)
    distance_matrix = compute_distance_matrix(cities)
    
    print(f"\nAnalyzing TSP with {len(cities)} cities")
    
    trial_results = run_multiple_trials(
        distance_matrix,
        num_trials=args.trials,
        num_agents=config.algorithm.num_agents,
        max_iterations=config.algorithm.max_iterations,
        swap_probability=config.algorithm.swap_probability
    )
    
    comparison = compare_with_baselines(
        distance_matrix,
        len(cities),
        trial_results["statistics"]["best_distance"]
    )
    
    output_dir = Path(config.output.output_directory)
    
    plot_statistical_analysis(trial_results, output_dir / "plots")
    
    sensitivity = plot_parameter_sensitivity(distance_matrix, output_dir / "plots")
    
    best_idx = trial_results["statistics"]["best_trial_idx"]
    random_tour = list(range(len(cities)))
    random.seed(0)
    random.shuffle(random_tour)
    
    create_comparison_map(
        cities,
        random_tour,
        trial_results["best_tours"][best_idx],
        save_path=str(output_dir / "maps" / "before_after_comparison.html")
    )
    
    generate_performance_report(
        cities,
        distance_matrix,
        trial_results,
        comparison,
        output_dir / "results" / "performance_report.txt"
    )
    
    print("\n" + "=" * 70)
    print("  Analysis Complete!")
    print("=" * 70)
    print(f"\nOutput files saved to: {output_dir.absolute()}")


if __name__ == "__main__":
    main()
