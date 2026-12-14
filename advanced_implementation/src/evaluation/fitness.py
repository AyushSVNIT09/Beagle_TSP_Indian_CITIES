"""
Fitness evaluation functions for BIOA-TSP.

This module provides functions to evaluate the quality (fitness)
of TSP tours based on total geodesic distance.
"""

from typing import List, Tuple
import numpy as np


def calculate_tour_distance(tour: List[int], distance_matrix: np.ndarray) -> float:
    """
    Calculate the total distance of a TSP tour.
    
    The tour is assumed to be a closed loop, returning to the starting city.
    
    Args:
        tour: List of city indices representing the tour order
        distance_matrix: Precomputed NxN distance matrix
        
    Returns:
        Total tour distance in kilometers
        
    Example:
        tour = [0, 2, 1, 3]  # Visit cities in order 0->2->1->3->0
        distance = calculate_tour_distance(tour, dist_matrix)
    """
    total_distance = 0.0
    n = len(tour)
    
    for i in range(n):
        from_city = tour[i]
        to_city = tour[(i + 1) % n]
        total_distance += distance_matrix[from_city, to_city]
    
    return total_distance


def evaluate_population(
    population: List[List[int]], 
    distance_matrix: np.ndarray
) -> List[float]:
    """
    Evaluate fitness (total distance) for all tours in a population.
    
    Args:
        population: List of tours (each tour is a list of city indices)
        distance_matrix: Precomputed distance matrix
        
    Returns:
        List of fitness values (distances) for each tour
    """
    return [calculate_tour_distance(tour, distance_matrix) for tour in population]


def find_best_agent(
    population: List[List[int]], 
    fitness_values: List[float]
) -> Tuple[List[int], float, int]:
    """
    Find the best agent (tour with minimum distance) in the population.
    
    Args:
        population: List of tours
        fitness_values: Corresponding fitness values
        
    Returns:
        Tuple of (best_tour, best_fitness, best_index)
    """
    best_idx = np.argmin(fitness_values)
    return population[best_idx].copy(), fitness_values[best_idx], best_idx


def find_worst_agent(
    population: List[List[int]], 
    fitness_values: List[float]
) -> Tuple[List[int], float, int]:
    """
    Find the worst agent (tour with maximum distance) in the population.
    
    Args:
        population: List of tours
        fitness_values: Corresponding fitness values
        
    Returns:
        Tuple of (worst_tour, worst_fitness, worst_index)
    """
    worst_idx = np.argmax(fitness_values)
    return population[worst_idx].copy(), fitness_values[worst_idx], worst_idx


def calculate_population_statistics(fitness_values: List[float]) -> dict:
    """
    Calculate statistics about the population's fitness.
    
    Args:
        fitness_values: List of fitness values
        
    Returns:
        Dictionary with statistics
    """
    arr = np.array(fitness_values)
    return {
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
    }


def is_valid_tour(tour: List[int], num_cities: int) -> bool:
    """
    Check if a tour is valid (visits each city exactly once).
    
    Args:
        tour: List of city indices
        num_cities: Expected number of cities
        
    Returns:
        True if tour is valid, False otherwise
    """
    if len(tour) != num_cities:
        return False
    
    if set(tour) != set(range(num_cities)):
        return False
    
    return True


def compare_tours(
    tour1: List[int], 
    tour2: List[int], 
    distance_matrix: np.ndarray
) -> dict:
    """
    Compare two tours and return comparison metrics.
    
    Args:
        tour1: First tour
        tour2: Second tour
        distance_matrix: Precomputed distance matrix
        
    Returns:
        Dictionary with comparison results
    """
    dist1 = calculate_tour_distance(tour1, distance_matrix)
    dist2 = calculate_tour_distance(tour2, distance_matrix)
    
    improvement = dist1 - dist2
    improvement_pct = (improvement / dist1) * 100 if dist1 > 0 else 0
    
    return {
        "tour1_distance": dist1,
        "tour2_distance": dist2,
        "improvement": improvement,
        "improvement_percent": improvement_pct,
        "tour2_is_better": dist2 < dist1,
    }
