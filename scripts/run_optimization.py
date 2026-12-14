#!/usr/bin/env python3
"""
Main entry point for BIOA-TSP optimization.

This script loads configuration, data, runs the BIOA algorithm,
and generates visualizations and results.

Usage:
    python scripts/run_optimization.py
    python scripts/run_optimization.py --config custom_config.yaml
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config.settings import load_config, BIOAConfig
from src.data.loader import load_cities, select_cities, print_cities_info
from src.data.distance import (
    compute_distance_matrix, 
    print_distance_matrix,
    calculate_tour_statistics
)
from src.algorithm.bioa import BIOA
from src.evaluation.fitness import calculate_tour_distance, compare_tours
from src.visualization.convergence import plot_convergence, plot_convergence_with_diversity
from src.visualization.route_map import create_route_map, create_animated_route


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="BIOA-TSP: Beagle-Inspired Optimization for TSP"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Print detailed progress"
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating plots"
    )
    parser.add_argument(
        "--no-map",
        action="store_true",
        help="Skip generating map"
    )
    return parser.parse_args()


def save_results(results: dict, cities: list, config: BIOAConfig) -> None:
    """Save optimization results to JSON file."""
    output_dir = Path(config.output.output_directory) / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tour_city_names = [cities[i].name for i in results["best_tour"]]
    
    output_data = {
        "timestamp": datetime.now().isoformat(),
        "algorithm": "BIOA (Beagle-Inspired Optimization Algorithm)",
        "problem": "Travelling Salesman Problem",
        "parameters": {
            "num_agents": config.algorithm.num_agents,
            "max_iterations": config.algorithm.max_iterations,
            "swap_probability": config.algorithm.swap_probability,
            "random_seed": config.algorithm.random_seed,
        },
        "results": {
            "best_distance_km": round(results["best_distance"], 2),
            "execution_time_seconds": round(results["execution_time"], 4),
            "initial_distance_km": round(results["initial_distance"], 2),
            "improvement_km": round(results["improvement"], 2),
            "improvement_percent": round(results["improvement_percent"], 2),
            "num_cities": results["num_cities"],
        },
        "best_tour": {
            "indices": results["best_tour"],
            "cities": tour_city_names,
            "route_description": " → ".join(tour_city_names) + f" → {tour_city_names[0]}"
        }
    }
    
    output_path = output_dir / config.output.results_file_name
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"Results saved to: {output_path}")


def main():
    """Main execution function."""
    args = parse_args()
    
    print("\n" + "=" * 70)
    print("  BIOA-TSP: Beagle-Inspired Optimization Algorithm")
    print("  for the Travelling Salesman Problem")
    print("=" * 70)
    
    print("\n[1/6] Loading configuration...")
    config = load_config(args.config)
    print(f"  - Agents: {config.algorithm.num_agents}")
    print(f"  - Iterations: {config.algorithm.max_iterations}")
    print(f"  - Swap Probability: {config.algorithm.swap_probability}")
    
    print("\n[2/6] Loading city data...")
    all_cities = load_cities(config.data.cities_file)
    print(f"  - Loaded {len(all_cities)} cities from dataset")
    
    selected_cities = select_cities(all_cities, config.data.selected_cities)
    print(f"  - Selected {len(selected_cities)} cities for TSP")
    
    if args.verbose:
        print_cities_info(selected_cities)
    
    print("\n[3/6] Computing distance matrix...")
    distance_matrix = compute_distance_matrix(selected_cities)
    
    stats = calculate_tour_statistics(distance_matrix, selected_cities)
    print(f"  - Min distance: {stats['min_distance']:.2f} km ({stats['closest_pair'][0]} ↔ {stats['closest_pair'][1]})")
    print(f"  - Max distance: {stats['max_distance']:.2f} km ({stats['farthest_pair'][0]} ↔ {stats['farthest_pair'][1]})")
    print(f"  - Mean distance: {stats['mean_distance']:.2f} km")
    
    if args.verbose and len(selected_cities) <= 10:
        print_distance_matrix(distance_matrix, selected_cities)
    
    print("\n[4/6] Running BIOA optimization...")
    bioa = BIOA(
        distance_matrix=distance_matrix,
        num_agents=config.algorithm.num_agents,
        max_iterations=config.algorithm.max_iterations,
        swap_probability=config.algorithm.swap_probability,
        random_seed=config.algorithm.random_seed
    )
    
    best_tour, best_distance, convergence_history = bioa.optimize(
        verbose=args.verbose,
        print_interval=50
    )
    
    results = bioa.get_results()
    
    print("\n[5/6] Generating visualizations...")
    
    output_dir = Path(config.output.output_directory)
    
    if not args.no_plots and config.output.save_convergence_plot:
        plot_path = output_dir / "plots" / config.output.convergence_plot_name
        plot_convergence(
            convergence_history,
            save_path=str(plot_path),
            title="BIOA Convergence - TSP Optimization",
            show=False
        )
        
        diversity_plot_path = output_dir / "plots" / "convergence_with_diversity.png"
        plot_convergence_with_diversity(
            bioa.convergence_history,
            bioa.diversity_history,
            save_path=str(diversity_plot_path),
            show=False
        )
    
    if not args.no_map and config.output.save_route_map:
        map_path = output_dir / "maps" / config.output.route_map_name
        create_route_map(
            selected_cities,
            best_tour,
            save_path=str(map_path),
            title=f"BIOA Optimized Route: {best_distance:.2f} km",
            route_color=config.visualization.route_color,
            route_weight=config.visualization.route_weight,
            marker_color=config.visualization.marker_color,
            start_marker_color=config.visualization.start_marker_color,
            zoom_start=config.visualization.map_zoom_start
        )
        
        animated_path = output_dir / "maps" / "animated_route.html"
        create_animated_route(
            selected_cities,
            best_tour,
            save_path=str(animated_path)
        )
    
    print("\n[6/6] Saving results...")
    if config.output.save_results_json:
        save_results(results, selected_cities, config)
    
    print("\n" + "=" * 70)
    print("  OPTIMIZATION COMPLETE")
    print("=" * 70)
    print(f"\n  Best Tour Distance: {best_distance:.2f} km")
    print(f"  Execution Time: {results['execution_time']:.4f} seconds")
    print(f"  Improvement: {results['improvement']:.2f} km ({results['improvement_percent']:.2f}%)")
    
    print("\n  Optimized Route:")
    tour_cities = [selected_cities[i].name for i in best_tour]
    route_str = " → ".join(tour_cities) + f" → {tour_cities[0]}"
    print(f"  {route_str}")
    
    print("\n" + "=" * 70)
    print(f"  Output files saved to: {output_dir.absolute()}")
    print("=" * 70 + "\n")
    
    return results


if __name__ == "__main__":
    main()
