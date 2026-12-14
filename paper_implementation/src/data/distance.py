"""
Geodesic distance computation for BIOA-TSP.

This module provides functions to compute geodesic (great-circle) distances
between cities and build distance matrices for TSP optimization.
"""

from typing import List, Tuple
import numpy as np
from geopy.distance import geodesic

from .loader import City


def geodesic_distance(city1: City, city2: City) -> float:
    """
    Compute geodesic distance between two cities.
    
    Uses the WGS-84 ellipsoid model for accurate Earth surface distance.
    
    Args:
        city1: First city
        city2: Second city
        
    Returns:
        Distance in kilometers
    """
    return geodesic(city1.coordinates, city2.coordinates).kilometers


def compute_distance_matrix(cities: List[City]) -> np.ndarray:
    """
    Compute the symmetric distance matrix for all city pairs.
    
    The matrix is precomputed once and used throughout optimization
    to avoid repeated geodesic calculations.
    
    Args:
        cities: List of City objects
        
    Returns:
        NxN numpy array where element [i,j] is the distance
        from city i to city j in kilometers
    """
    n = len(cities)
    matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i + 1, n):
            dist = geodesic_distance(cities[i], cities[j])
            matrix[i, j] = dist
            matrix[j, i] = dist
    
    return matrix


def get_distance(
    distance_matrix: np.ndarray, 
    city_idx1: int, 
    city_idx2: int
) -> float:
    """
    Get distance between two cities from precomputed matrix.
    
    Args:
        distance_matrix: Precomputed distance matrix
        city_idx1: Index of first city
        city_idx2: Index of second city
        
    Returns:
        Distance in kilometers
    """
    return distance_matrix[city_idx1, city_idx2]


def print_distance_matrix(
    distance_matrix: np.ndarray, 
    cities: List[City],
    max_display: int = 10
) -> None:
    """
    Print a formatted distance matrix.
    
    Args:
        distance_matrix: The distance matrix to print
        cities: List of cities (for names)
        max_display: Maximum number of cities to display
    """
    n = min(len(cities), max_display)
    
    names = [city.name[:8] for city in cities[:n]]
    
    print(f"\n{'Distance Matrix (km)':^{9*(n+1)}}")
    print("=" * (9 * (n + 1)))
    
    header = f"{'':>8} " + " ".join(f"{name:>8}" for name in names)
    print(header)
    print("-" * (9 * (n + 1)))
    
    for i in range(n):
        row = f"{names[i]:>8} "
        row += " ".join(f"{distance_matrix[i,j]:>8.1f}" for j in range(n))
        print(row)
    
    if len(cities) > max_display:
        print(f"\n... (showing {max_display} of {len(cities)} cities)")
    
    print()


def get_nearest_neighbor_tour(distance_matrix: np.ndarray, start: int = 0) -> List[int]:
    """
    Generate a tour using the nearest neighbor heuristic.
    
    This can be used to generate a good initial solution or
    for comparison with BIOA results.
    
    Args:
        distance_matrix: Precomputed distance matrix
        start: Starting city index
        
    Returns:
        List of city indices representing the tour
    """
    n = distance_matrix.shape[0]
    visited = [False] * n
    tour = [start]
    visited[start] = True
    
    current = start
    for _ in range(n - 1):
        nearest = None
        nearest_dist = float('inf')
        
        for j in range(n):
            if not visited[j] and distance_matrix[current, j] < nearest_dist:
                nearest = j
                nearest_dist = distance_matrix[current, j]
        
        tour.append(nearest)
        visited[nearest] = True
        current = nearest
    
    return tour


def calculate_tour_statistics(
    distance_matrix: np.ndarray,
    cities: List[City]
) -> dict:
    """
    Calculate statistics about the distance matrix.
    
    Args:
        distance_matrix: Precomputed distance matrix
        cities: List of cities
        
    Returns:
        Dictionary with statistics
    """
    n = len(cities)
    
    upper_triangle = distance_matrix[np.triu_indices(n, k=1)]
    
    min_idx = np.unravel_index(
        np.argmin(distance_matrix + np.eye(n) * 1e10), 
        distance_matrix.shape
    )
    max_idx = np.unravel_index(np.argmax(distance_matrix), distance_matrix.shape)
    
    return {
        "num_cities": n,
        "min_distance": float(np.min(upper_triangle)),
        "max_distance": float(np.max(upper_triangle)),
        "mean_distance": float(np.mean(upper_triangle)),
        "std_distance": float(np.std(upper_triangle)),
        "closest_pair": (cities[min_idx[0]].name, cities[min_idx[1]].name),
        "farthest_pair": (cities[max_idx[0]].name, cities[max_idx[1]].name),
    }
