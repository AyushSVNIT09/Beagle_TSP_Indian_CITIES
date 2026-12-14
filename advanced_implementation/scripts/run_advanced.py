#!/usr/bin/env python3
"""
Advanced BIOA implementations comparison script.

This script compares:
1. Base BIOA (paper implementation)
2. Adaptive BIOA (A-BIOA)
3. Hybrid BIOA with 2-opt (H-BIOA)
4. Combined Adaptive + Hybrid (AH-BIOA)
"""

import sys
from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config.settings import load_config
from src.data.loader import load_cities, select_cities
from src.data.distance import compute_distance_matrix
from src.algorithm.bioa import BIOA
from src.algorithm.bioa_adaptive import AdaptiveBIOA
from src.algorithm.bioa_hybrid import HybridBIOA


def run_comparison(distance_matrix: np.ndarray, num_trials: int = 5):
    """Run comparison of all BIOA variants."""
    
    results = {
        "Base BIOA": {"distances": [], "times": []},
        "Adaptive BIOA": {"distances": [], "times": []},
        "Hybrid BIOA": {"distances": [], "times": []},
    }
    
    print("\n" + "=" * 70)
    print("BIOA Variants Comparison")
    print("=" * 70)
    
    for trial in range(num_trials):
        seed = trial * 100 + 42
        print(f"\n--- Trial {trial + 1}/{num_trials} ---")
        
        # Base BIOA
        bioa = BIOA(
            distance_matrix=distance_matrix,
            num_agents=20,
            max_iterations=200,
            swap_probability=0.2,  # Paper default
            random_seed=seed
        )
        start = time.perf_counter()
        _, dist, _ = bioa.optimize(verbose=False)
        elapsed = time.perf_counter() - start
        results["Base BIOA"]["distances"].append(dist)
        results["Base BIOA"]["times"].append(elapsed)
        print(f"  Base BIOA:     {dist:.2f} km ({elapsed:.4f}s)")
        
        # Adaptive BIOA
        adaptive = AdaptiveBIOA(
            distance_matrix=distance_matrix,
            num_agents=20,
            max_iterations=200,
            base_swap_probability=0.1,
            random_seed=seed
        )
        start = time.perf_counter()
        _, dist, _ = adaptive.optimize(verbose=False)
        elapsed = time.perf_counter() - start
        results["Adaptive BIOA"]["distances"].append(dist)
        results["Adaptive BIOA"]["times"].append(elapsed)
        print(f"  Adaptive BIOA: {dist:.2f} km ({elapsed:.4f}s)")
        
        # Hybrid BIOA
        hybrid = HybridBIOA(
            distance_matrix=distance_matrix,
            num_agents=20,
            max_iterations=200,
            swap_probability=0.1,
            random_seed=seed,
            local_search_frequency=10,
            local_search_top_k=0.3
        )
        start = time.perf_counter()
        _, dist, _ = hybrid.optimize(verbose=False)
        elapsed = time.perf_counter() - start
        results["Hybrid BIOA"]["distances"].append(dist)
        results["Hybrid BIOA"]["times"].append(elapsed)
        print(f"  Hybrid BIOA:   {dist:.2f} km ({elapsed:.4f}s)")
    
    return results


def print_summary(results: dict):
    """Print summary statistics."""
    print("\n" + "=" * 70)
    print("Summary Statistics")
    print("=" * 70)
    
    print(f"\n{'Algorithm':<20} {'Best':<12} {'Mean':<12} {'Std':<10} {'Time':<10}")
    print("-" * 64)
    
    base_mean = np.mean(results["Base BIOA"]["distances"])
    
    for name, data in results.items():
        distances = np.array(data["distances"])
        times = np.array(data["times"])
        
        best = np.min(distances)
        mean = np.mean(distances)
        std = np.std(distances)
        avg_time = np.mean(times)
        
        improvement = (base_mean - mean) / base_mean * 100
        
        print(f"{name:<20} {best:<12.2f} {mean:<12.2f} {std:<10.2f} {avg_time:<10.4f}")
    
    print("\n" + "-" * 64)
    print("Improvement over Base BIOA:")
    for name, data in results.items():
        if name == "Base BIOA":
            continue
        mean = np.mean(data["distances"])
        improvement = (base_mean - mean) / base_mean * 100
        print(f"  {name}: {improvement:+.2f}%")


def plot_comparison(results: dict, save_path: Path):
    """Create comparison visualization."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Box plot of distances
    ax1 = axes[0]
    data = [results[name]["distances"] for name in results.keys()]
    labels = list(results.keys())
    bp = ax1.boxplot(data, labels=labels, patch_artist=True)
    colors = ['lightblue', 'lightgreen', 'lightsalmon']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    ax1.set_ylabel('Tour Distance (km)')
    ax1.set_title('Distance Distribution by Algorithm')
    ax1.grid(True, alpha=0.3)
    
    # Bar chart of mean distances
    ax2 = axes[1]
    means = [np.mean(results[name]["distances"]) for name in results.keys()]
    stds = [np.std(results[name]["distances"]) for name in results.keys()]
    x = range(len(labels))
    bars = ax2.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor='black')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel('Mean Tour Distance (km)')
    ax2.set_title('Mean Distance Comparison')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, mean in zip(bars, means):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f'{mean:.0f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nComparison plot saved to: {save_path}")


def main():
    """Main comparison function."""
    print("\n" + "=" * 70)
    print("  Advanced BIOA Implementation Comparison")
    print("=" * 70)
    
    # Load data
    config = load_config("config.yaml")
    all_cities = load_cities(config.data.cities_file)
    cities = select_cities(all_cities, config.data.selected_cities)
    distance_matrix = compute_distance_matrix(cities)
    
    print(f"\nProblem: {len(cities)} cities")
    print(f"Cities: {', '.join(c.name for c in cities)}")
    
    # Run comparison
    results = run_comparison(distance_matrix, num_trials=10)
    
    # Print summary
    print_summary(results)
    
    # Create visualization
    output_dir = Path("outputs/plots")
    plot_comparison(results, output_dir / "algorithm_comparison.png")
    
    print("\n" + "=" * 70)
    print("  Comparison Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
