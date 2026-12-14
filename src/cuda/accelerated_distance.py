"""
GPU-accelerated distance matrix computation.

This module provides CUDA-accelerated geodesic distance calculations
for large TSP instances where GPU parallelization becomes beneficial.

=============================================================================
HOW CUDA HELPS: DISTANCE MATRIX COMPUTATION
=============================================================================

PROBLEM:
    For n cities, we need to compute n×n = n² distances.
    Example: 100 cities = 10,000 distance calculations
             500 cities = 250,000 distance calculations

CPU APPROACH (Sequential):
    for i in range(n):
        for j in range(n):
            matrix[i,j] = geodesic_distance(city_i, city_j)
    
    Time Complexity: O(n²) sequential operations
    For 500 cities: 250,000 sequential calculations

GPU APPROACH (Parallel):
    Launch n² GPU threads simultaneously
    Each thread computes ONE distance: matrix[thread_i, thread_j]
    
    Time Complexity: O(1) parallel time (ignoring memory transfer)
    For 500 cities: 250,000 calculations happen IN PARALLEL
    
    Actual speedup: 10-100x for large n (limited by memory bandwidth)

MEMORY LAYOUT:
    Input:  coordinates[n, 2] - latitude, longitude for each city
    Output: distances[n, n]   - symmetric distance matrix
    
    GPU Memory: ~8 bytes × n² for float64 distances
    500 cities: ~2 MB GPU memory (trivial for modern GPUs)

=============================================================================
"""

import numpy as np
from typing import List, Optional
import math

from ..data.loader import City
from .gpu_utils import is_gpu_available, GPU_BACKEND, should_use_gpu


# Earth's radius in kilometers
EARTH_RADIUS_KM = 6371.0


def haversine_cpu(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    CPU implementation of Haversine formula.
    
    The Haversine formula calculates the great-circle distance between
    two points on a sphere given their latitudes and longitudes.
    """
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    
    a = math.sin(dlat / 2) ** 2 + \
        math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    
    return EARTH_RADIUS_KM * c


def compute_distance_matrix_cpu(cities: List[City]) -> np.ndarray:
    """CPU implementation of distance matrix computation."""
    n = len(cities)
    matrix = np.zeros((n, n), dtype=np.float64)
    
    for i in range(n):
        for j in range(i + 1, n):
            dist = haversine_cpu(
                cities[i].latitude, cities[i].longitude,
                cities[j].latitude, cities[j].longitude
            )
            matrix[i, j] = dist
            matrix[j, i] = dist
    
    return matrix


def compute_distance_matrix_cupy(coords: np.ndarray) -> np.ndarray:
    """
    CuPy GPU implementation of distance matrix computation.
    
    This uses vectorized operations that execute on GPU.
    
    HOW IT WORKS:
    1. Transfer coordinates to GPU memory
    2. Use broadcasting to compute all distances in parallel
    3. Transfer result back to CPU
    
    The key insight is that NumPy/CuPy broadcasting allows us to
    compute all n² distances with a single vectorized operation.
    """
    import cupy as cp
    
    # Transfer to GPU
    coords_gpu = cp.asarray(coords)
    
    lat = coords_gpu[:, 0]
    lon = coords_gpu[:, 1]
    
    # Convert to radians
    lat_rad = cp.radians(lat)
    lon_rad = cp.radians(lon)
    
    # Broadcasting: create n×n matrices
    # lat_rad[:, None] has shape (n, 1)
    # lat_rad[None, :] has shape (1, n)
    # Subtraction broadcasts to (n, n)
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    
    # Haversine formula (vectorized)
    a = cp.sin(dlat / 2) ** 2 + \
        cp.cos(lat_rad[:, None]) * cp.cos(lat_rad[None, :]) * cp.sin(dlon / 2) ** 2
    c = 2 * cp.arcsin(cp.sqrt(a))
    
    distances = EARTH_RADIUS_KM * c
    
    # Transfer back to CPU
    return cp.asnumpy(distances)


def compute_distance_matrix_numba(coords: np.ndarray) -> np.ndarray:
    """
    Numba CUDA implementation of distance matrix computation.
    
    This uses explicit CUDA kernels for maximum control.
    
    HOW IT WORKS:
    1. Define a CUDA kernel function that runs on each GPU thread
    2. Each thread computes distance[i, j] for its assigned (i, j)
    3. Launch kernel with n×n threads organized in blocks
    """
    from numba import cuda
    import math
    
    @cuda.jit
    def haversine_kernel(coords, distances, n):
        """
        CUDA kernel for parallel distance computation.
        
        Each thread computes one element of the distance matrix.
        Thread (i, j) computes distances[i, j].
        """
        i, j = cuda.grid(2)  # Get 2D thread index
        
        if i < n and j < n:
            if i == j:
                distances[i, j] = 0.0
            else:
                lat1 = math.radians(coords[i, 0])
                lon1 = math.radians(coords[i, 1])
                lat2 = math.radians(coords[j, 0])
                lon2 = math.radians(coords[j, 1])
                
                dlat = lat2 - lat1
                dlon = lon2 - lon1
                
                a = math.sin(dlat / 2) ** 2 + \
                    math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
                c = 2 * math.asin(math.sqrt(a))
                
                distances[i, j] = 6371.0 * c
    
    n = coords.shape[0]
    
    # Allocate GPU memory
    coords_device = cuda.to_device(coords)
    distances_device = cuda.device_array((n, n), dtype=np.float64)
    
    # Configure kernel launch
    # Use 16×16 thread blocks (256 threads per block)
    threads_per_block = (16, 16)
    blocks_per_grid_x = (n + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_per_grid_y = (n + threads_per_block[1] - 1) // threads_per_block[1]
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)
    
    # Launch kernel
    haversine_kernel[blocks_per_grid, threads_per_block](
        coords_device, distances_device, n
    )
    
    # Copy result back to CPU
    return distances_device.copy_to_host()


def compute_distance_matrix_torch(coords: np.ndarray) -> np.ndarray:
    """
    PyTorch GPU implementation of distance matrix computation.
    
    Similar to CuPy but using PyTorch tensors.
    """
    import torch
    
    device = torch.device("cuda")
    coords_tensor = torch.tensor(coords, dtype=torch.float64, device=device)
    
    lat = coords_tensor[:, 0]
    lon = coords_tensor[:, 1]
    
    lat_rad = torch.deg2rad(lat)
    lon_rad = torch.deg2rad(lon)
    
    dlat = lat_rad.unsqueeze(1) - lat_rad.unsqueeze(0)
    dlon = lon_rad.unsqueeze(1) - lon_rad.unsqueeze(0)
    
    a = torch.sin(dlat / 2) ** 2 + \
        torch.cos(lat_rad.unsqueeze(1)) * torch.cos(lat_rad.unsqueeze(0)) * \
        torch.sin(dlon / 2) ** 2
    c = 2 * torch.arcsin(torch.sqrt(a))
    
    distances = EARTH_RADIUS_KM * c
    
    return distances.cpu().numpy()


def compute_distance_matrix_gpu(
    cities: List[City],
    force_gpu: bool = False
) -> np.ndarray:
    """
    Compute distance matrix with automatic CPU/GPU selection.
    
    This is the main entry point that automatically chooses the best
    backend based on problem size and available hardware.
    
    Args:
        cities: List of City objects
        force_gpu: Force GPU usage even for small problems
        
    Returns:
        n×n distance matrix in kilometers
        
    Performance Comparison (approximate):
    ┌─────────────┬──────────────┬──────────────┬───────────┐
    │ Cities (n)  │ CPU Time     │ GPU Time     │ Speedup   │
    ├─────────────┼──────────────┼──────────────┼───────────┤
    │ 10          │ 0.001s       │ 0.01s        │ 0.1x      │
    │ 50          │ 0.02s        │ 0.01s        │ 2x        │
    │ 100         │ 0.08s        │ 0.01s        │ 8x        │
    │ 500         │ 2.0s         │ 0.05s        │ 40x       │
    │ 1000        │ 8.0s         │ 0.15s        │ 53x       │
    └─────────────┴──────────────┴──────────────┴───────────┘
    Note: GPU times include memory transfer overhead
    """
    n = len(cities)
    
    # Decide whether to use GPU
    use_gpu = force_gpu or should_use_gpu("distance_matrix", n)
    
    if not use_gpu or not is_gpu_available():
        return compute_distance_matrix_cpu(cities)
    
    # Prepare coordinates array
    coords = np.array([[c.latitude, c.longitude] for c in cities], dtype=np.float64)
    
    # Use appropriate GPU backend
    if GPU_BACKEND == "cupy":
        return compute_distance_matrix_cupy(coords)
    elif GPU_BACKEND == "numba":
        return compute_distance_matrix_numba(coords)
    elif GPU_BACKEND == "torch":
        return compute_distance_matrix_torch(coords)
    else:
        return compute_distance_matrix_cpu(cities)


def benchmark_distance_matrix(cities: List[City], iterations: int = 5) -> dict:
    """
    Benchmark CPU vs GPU distance matrix computation.
    
    Args:
        cities: List of cities
        iterations: Number of iterations for timing
        
    Returns:
        Dictionary with benchmark results
    """
    import time
    
    n = len(cities)
    coords = np.array([[c.latitude, c.longitude] for c in cities], dtype=np.float64)
    
    results = {"n_cities": n, "cpu_time": None, "gpu_time": None, "speedup": None}
    
    # Benchmark CPU
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        _ = compute_distance_matrix_cpu(cities)
        times.append(time.perf_counter() - start)
    results["cpu_time"] = np.mean(times)
    
    # Benchmark GPU if available
    if is_gpu_available():
        # Warm-up
        if GPU_BACKEND == "cupy":
            _ = compute_distance_matrix_cupy(coords)
        elif GPU_BACKEND == "numba":
            _ = compute_distance_matrix_numba(coords)
        elif GPU_BACKEND == "torch":
            _ = compute_distance_matrix_torch(coords)
        
        times = []
        for _ in range(iterations):
            start = time.perf_counter()
            if GPU_BACKEND == "cupy":
                _ = compute_distance_matrix_cupy(coords)
            elif GPU_BACKEND == "numba":
                _ = compute_distance_matrix_numba(coords)
            elif GPU_BACKEND == "torch":
                _ = compute_distance_matrix_torch(coords)
            times.append(time.perf_counter() - start)
        results["gpu_time"] = np.mean(times)
        results["speedup"] = results["cpu_time"] / results["gpu_time"]
    
    return results
