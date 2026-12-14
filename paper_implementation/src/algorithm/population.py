"""
Population management for BIOA-TSP.

This module handles initialization and management of the
population of candidate solutions (tours).
"""

from typing import List, Optional
import random
import numpy as np


def initialize_population(
    num_cities: int, 
    num_agents: int,
    seed: Optional[int] = None
) -> List[List[int]]:
    """
    Initialize a population of random tours.
    
    Each tour is a random permutation of city indices,
    representing a valid TSP solution.
    
    Args:
        num_cities: Number of cities in the TSP instance
        num_agents: Number of agents (tours) in the population
        seed: Random seed for reproducibility
        
    Returns:
        List of tours, where each tour is a list of city indices
        
    Example:
        population = initialize_population(5, 3)
        # Might return:
        # [[0, 3, 1, 4, 2],
        #  [2, 0, 4, 1, 3],
        #  [1, 4, 2, 3, 0]]
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    population = []
    base_tour = list(range(num_cities))
    
    for _ in range(num_agents):
        tour = base_tour.copy()
        random.shuffle(tour)
        population.append(tour)
    
    return population


def initialize_population_with_heuristic(
    num_cities: int,
    num_agents: int,
    distance_matrix: np.ndarray,
    heuristic_ratio: float = 0.2,
    seed: Optional[int] = None
) -> List[List[int]]:
    """
    Initialize population with a mix of random and heuristic solutions.
    
    A portion of the population is initialized using nearest neighbor
    heuristic from different starting cities, while the rest are random.
    This can help the algorithm start with better initial solutions.
    
    Args:
        num_cities: Number of cities
        num_agents: Population size
        distance_matrix: Precomputed distance matrix
        heuristic_ratio: Fraction of population to initialize with heuristic
        seed: Random seed
        
    Returns:
        List of tours
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    population = []
    num_heuristic = int(num_agents * heuristic_ratio)
    
    for i in range(num_heuristic):
        start_city = i % num_cities
        tour = nearest_neighbor_tour(distance_matrix, start_city)
        population.append(tour)
    
    base_tour = list(range(num_cities))
    for _ in range(num_agents - num_heuristic):
        tour = base_tour.copy()
        random.shuffle(tour)
        population.append(tour)
    
    return population


def nearest_neighbor_tour(
    distance_matrix: np.ndarray, 
    start: int = 0
) -> List[int]:
    """
    Generate a tour using nearest neighbor heuristic.
    
    Args:
        distance_matrix: Precomputed distance matrix
        start: Starting city index
        
    Returns:
        Tour as list of city indices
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
        
        if nearest is not None:
            tour.append(nearest)
            visited[nearest] = True
            current = nearest
    
    return tour


def get_population_diversity(population: List[List[int]]) -> float:
    """
    Calculate diversity of the population.
    
    Measures how different the tours are from each other.
    Higher values indicate more diverse population.
    
    Args:
        population: List of tours
        
    Returns:
        Diversity score (0 to 1)
    """
    if len(population) < 2:
        return 0.0
    
    total_diff = 0
    comparisons = 0
    n = len(population[0])
    
    for i in range(len(population)):
        for j in range(i + 1, len(population)):
            diff = sum(1 for a, b in zip(population[i], population[j]) if a != b)
            total_diff += diff
            comparisons += 1
    
    max_diff = n * comparisons
    return total_diff / max_diff if max_diff > 0 else 0.0


def replace_worst(
    population: List[List[int]],
    fitness_values: List[float],
    new_tour: List[int],
    new_fitness: float
) -> tuple:
    """
    Replace the worst tour in population if new tour is better.
    
    Args:
        population: Current population
        fitness_values: Current fitness values
        new_tour: Candidate tour
        new_fitness: Fitness of candidate
        
    Returns:
        Tuple of (updated_population, updated_fitness, was_replaced)
    """
    worst_idx = np.argmax(fitness_values)
    
    if new_fitness < fitness_values[worst_idx]:
        population[worst_idx] = new_tour.copy()
        fitness_values[worst_idx] = new_fitness
        return population, fitness_values, True
    
    return population, fitness_values, False
