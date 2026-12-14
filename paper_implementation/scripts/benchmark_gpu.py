#!/usr/bin/env python3
"""
GPU Benchmark Script for BIOA-TSP.

This script benchmarks CPU vs GPU performance across different
problem sizes to demonstrate when GPU acceleration is beneficial.

Usage:
    python scripts/benchmark_gpu.py
"""

import sys
from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.cuda.gpu_utils import is_gpu_available, get_gpu_info, print_gpu_status
from src.cuda.accelerated_distance import (
    compute_distance_matrix_cpu,
    compute_distance_matrix_gpu,
    benchmark_distance_matrix
)
from src.cuda.accelerated_fitness import evaluate_population_cpu, evaluate_population_gpu
from src.data.loader import City
from src.algorithm.population import initialize_population


def generate_random_cities(n: int, seed: int = 42) -> list:
    """Generate n random cities for benchmarking."""
    np.random.seed(seed)
    cities = []
    for i in range(n):
        lat = np.random.uniform(8, 35)   # India's latitude range
        lon = np.random.uniform(68, 97)  # India's longitude range
        cities.append(City(
            name=f"City_{i}",
            latitude=lat,
            longitude=lon
        ))
    return cities


def benchmark_distance_computation():
    """Benchmark distance matrix computation."""
    print("\n" + "=" * 70)
    print("BENCHMARK: Distance Matrix Computation")
    print("=" * 70)
    
    city_counts = [10, 25, 50, 100, 200, 500]
    results = {"n": [], "cpu_time": [], "gpu_time": [], "speedup": []}
    
    print(f"\n{'Cities':<10} {'CPU Time':<15} {'GPU Time':<15} {'Speedup':<10}")
    print("-" * 50)
    
    for n in city_counts:
        cities = generate_random_cities(n)
        
        # CPU benchmark
        times = []
        for _ in range(3):
            start = time.perf_counter()
            _ = compute_distance_matrix_cpu(cities)
            times.append(time.perf_counter() - start)
        cpu_time = np.mean(times)
        
        results["n"].append(n)
        results["cpu_time"].append(cpu_time)
        
        # GPU benchmark (if available)
        if is_gpu_available():
            # Warm-up
            _ = compute_distance_matrix_gpu(cities, force_gpu=True)
            
            times = []
            for _ in range(3):
                start = time.perf_counter()
                _ = compute_distance_matrix_gpu(cities, force_gpu=True)
                times.append(time.perf_counter() - start)
            gpu_time = np.mean(times)
            speedup = cpu_time / gpu_time
            
            results["gpu_time"].append(gpu_time)
            results["speedup"].append(speedup)
            
            print(f"{n:<10} {cpu_time:<15.6f} {gpu_time:<15.6f} {speedup:<10.2f}x")
        else:
            results["gpu_time"].append(None)
            results["speedup"].append(None)
            print(f"{n:<10} {cpu_time:<15.6f} {'N/A':<15} {'N/A':<10}")
    
    return results


def benchmark_fitness_evaluation():
    """Benchmark population fitness evaluation."""
    print("\n" + "=" * 70)
    print("BENCHMARK: Population Fitness Evaluation")
    print("=" * 70)
    
    n_cities = 50
    population_sizes = [20, 50, 100, 200, 500, 1000]
    
    cities = generate_random_cities(n_cities)
    distance_matrix = compute_distance_matrix_cpu(cities)
    
    results = {"pop_size": [], "cpu_time": [], "gpu_time": [], "speedup": []}
    
    print(f"\nCities: {n_cities}")
    print(f"\n{'Population':<12} {'CPU Time':<15} {'GPU Time':<15} {'Speedup':<10}")
    print("-" * 52)
    
    for pop_size in population_sizes:
        population = initialize_population(n_cities, pop_size, seed=42)
        
        # CPU benchmark
        times = []
        for _ in range(5):
            start = time.perf_counter()
            _ = evaluate_population_cpu(population, distance_matrix)
            times.append(time.perf_counter() - start)
        cpu_time = np.mean(times)
        
        results["pop_size"].append(pop_size)
        results["cpu_time"].append(cpu_time)
        
        # GPU benchmark
        if is_gpu_available():
            # Warm-up
            _ = evaluate_population_gpu(population, distance_matrix, force_gpu=True)
            
            times = []
            for _ in range(5):
                start = time.perf_counter()
                _ = evaluate_population_gpu(population, distance_matrix, force_gpu=True)
                times.append(time.perf_counter() - start)
            gpu_time = np.mean(times)
            speedup = cpu_time / gpu_time
            
            results["gpu_time"].append(gpu_time)
            results["speedup"].append(speedup)
            
            print(f"{pop_size:<12} {cpu_time:<15.6f} {gpu_time:<15.6f} {speedup:<10.2f}x")
        else:
            results["gpu_time"].append(None)
            results["speedup"].append(None)
            print(f"{pop_size:<12} {cpu_time:<15.6f} {'N/A':<15} {'N/A':<10}")
    
    return results


def benchmark_full_optimization():
    """Benchmark full BIOA optimization."""
    print("\n" + "=" * 70)
    print("BENCHMARK: Full BIOA Optimization")
    print("=" * 70)
    
    from src.algorithm.bioa import BIOA
    
    try:
        from src.algorithm.bioa_gpu import BIOA_GPU
        has_gpu_bioa = True
    except ImportError:
        has_gpu_bioa = False
    
    configs = [
        {"cities": 20, "agents": 20, "iterations": 100},
        {"cities": 50, "agents": 50, "iterations": 100},
        {"cities": 100, "agents": 100, "iterations": 100},
    ]
    
    print(f"\n{'Config':<25} {'CPU Time':<12} {'GPU Time':<12} {'Speedup':<10}")
    print("-" * 59)
    
    for config in configs:
        cities = generate_random_cities(config["cities"])
        distance_matrix = compute_distance_matrix_cpu(cities)
        
        # CPU BIOA
        bioa_cpu = BIOA(
            distance_matrix=distance_matrix,
            num_agents=config["agents"],
            max_iterations=config["iterations"],
            random_seed=42
        )
        
        start = time.perf_counter()
        bioa_cpu.optimize(verbose=False)
        cpu_time = time.perf_counter() - start
        
        config_str = f"{config['cities']}c/{config['agents']}a/{config['iterations']}i"
        
        # GPU BIOA
        if has_gpu_bioa and is_gpu_available():
            bioa_gpu = BIOA_GPU(
                distance_matrix=distance_matrix,
                num_agents=config["agents"],
                max_iterations=config["iterations"],
                random_seed=42,
                force_gpu=True,
                verbose_gpu=False
            )
            
            start = time.perf_counter()
            bioa_gpu.optimize(verbose=False)
            gpu_time = time.perf_counter() - start
            
            speedup = cpu_time / gpu_time
            print(f"{config_str:<25} {cpu_time:<12.4f} {gpu_time:<12.4f} {speedup:<10.2f}x")
        else:
            print(f"{config_str:<25} {cpu_time:<12.4f} {'N/A':<12} {'N/A':<10}")


def plot_benchmark_results(dist_results: dict, fitness_results: dict, save_dir: Path):
    """Create benchmark visualization plots."""
    save_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Distance matrix benchmark
    ax1 = axes[0]
    ax1.plot(dist_results["n"], dist_results["cpu_time"], 'b-o', label='CPU', linewidth=2)
    if dist_results["gpu_time"][0] is not None:
        gpu_times = [t if t else 0 for t in dist_results["gpu_time"]]
        ax1.plot(dist_results["n"], gpu_times, 'g-s', label='GPU', linewidth=2)
    ax1.set_xlabel('Number of Cities')
    ax1.set_ylabel('Time (seconds)')
    ax1.set_title('Distance Matrix Computation')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Fitness evaluation benchmark
    ax2 = axes[1]
    ax2.plot(fitness_results["pop_size"], fitness_results["cpu_time"], 'b-o', label='CPU', linewidth=2)
    if fitness_results["gpu_time"][0] is not None:
        gpu_times = [t if t else 0 for t in fitness_results["gpu_time"]]
        ax2.plot(fitness_results["pop_size"], gpu_times, 'g-s', label='GPU', linewidth=2)
    ax2.set_xlabel('Population Size')
    ax2.set_ylabel('Time (seconds)')
    ax2.set_title('Fitness Evaluation (50 cities)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(save_dir / "gpu_benchmark.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nBenchmark plot saved to: {save_dir / 'gpu_benchmark.png'}")


def main():
    """Run all benchmarks."""
    print("\n" + "=" * 70)
    print("  BIOA-TSP GPU BENCHMARK")
    print("=" * 70)
    
    # Print GPU status
    print_gpu_status()
    
    # Run benchmarks
    dist_results = benchmark_distance_computation()
    fitness_results = benchmark_fitness_evaluation()
    benchmark_full_optimization()
    
    # Create plots
    output_dir = Path("outputs/plots")
    plot_benchmark_results(dist_results, fitness_results, output_dir)
    
    # Summary
    print("\n" + "=" * 70)
    print("  BENCHMARK SUMMARY")
    print("=" * 70)
    
    if is_gpu_available():
        print("\n✓ GPU acceleration is available and working")
        print("\nRecommendations:")
        print("  • Use GPU for problems with > 50 cities")
        print("  • Use GPU for populations > 100 agents")
        print("  • For small problems, CPU is faster (no transfer overhead)")
    else:
        print("\n✗ No GPU available - using CPU only")
        print("\nTo enable GPU acceleration, install one of:")
        print("  • CuPy:  pip install cupy-cuda11x")
        print("  • Numba: pip install numba")
        print("  • PyTorch: pip install torch")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
