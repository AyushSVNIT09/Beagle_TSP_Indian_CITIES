"""
Beagle-Inspired Optimization Algorithm (BIOA) for TSP.

This module implements the main BIOA class that orchestrates
the optimization process for solving the Travelling Salesman Problem.

The algorithm is inspired by the cooperative hunting behavior of beagle dogs:
- Population of agents represents a pack of beagles
- Each agent's tour represents a hunting path
- The best agent (leader) guides others through the hunt_update mechanism
- Followers partially imitate the leader while maintaining exploration
"""

from typing import List, Tuple, Optional
import random
import time
import numpy as np

from .operators import hunt_update, greedy_selection
from .population import initialize_population, get_population_diversity
from ..evaluation.fitness import (
    calculate_tour_distance,
    evaluate_population,
    find_best_agent,
    calculate_population_statistics
)


class BIOA:
    """
    Beagle-Inspired Optimization Algorithm for TSP.
    
    This class implements the complete BIOA optimization loop:
    1. Initialize population of random tours
    2. Evaluate fitness (total distance) of each tour
    3. Identify the leader (best tour)
    4. Apply hunt_update to followers based on leader
    5. Greedy selection to keep better solutions
    6. Repeat until max iterations reached
    
    Attributes:
        distance_matrix: Precomputed NxN distance matrix
        num_agents: Population size
        max_iterations: Maximum number of iterations
        swap_probability: Probability of swap in hunt_update
        random_seed: Seed for reproducibility
    """
    
    def __init__(
        self,
        distance_matrix: np.ndarray,
        num_agents: int = 20,
        max_iterations: int = 200,
        swap_probability: float = 0.2,
        random_seed: Optional[int] = None
    ):
        """
        Initialize the BIOA optimizer.
        
        Args:
            distance_matrix: Precomputed distance matrix for cities
            num_agents: Number of agents in the population
            max_iterations: Maximum iterations to run
            swap_probability: Probability of swap during hunt_update
            random_seed: Random seed for reproducibility
        """
        self.distance_matrix = distance_matrix
        self.num_cities = distance_matrix.shape[0]
        self.num_agents = num_agents
        self.max_iterations = max_iterations
        self.swap_probability = swap_probability
        self.random_seed = random_seed
        
        self.population: List[List[int]] = []
        self.fitness_values: List[float] = []
        self.best_tour: List[int] = []
        self.best_distance: float = float('inf')
        self.convergence_history: List[float] = []
        self.diversity_history: List[float] = []
        
        self._iteration = 0
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None
    
    def _initialize(self) -> None:
        """Initialize the population and evaluate initial fitness."""
        if self.random_seed is not None:
            random.seed(self.random_seed)
            np.random.seed(self.random_seed)
        
        self.population = initialize_population(
            self.num_cities,
            self.num_agents,
            self.random_seed
        )
        
        self.fitness_values = evaluate_population(
            self.population,
            self.distance_matrix
        )
        
        self.best_tour, self.best_distance, _ = find_best_agent(
            self.population,
            self.fitness_values
        )
        
        self.convergence_history = [self.best_distance]
        self.diversity_history = [get_population_diversity(self.population)]
    
    def _iteration_step(self) -> None:
        """
        Perform one iteration of the BIOA algorithm.
        
        This implements the core hunt-update process:
        1. Identify current leader (best agent)
        2. For each follower, apply hunt_update based on leader
        3. Evaluate new fitness
        4. Apply greedy selection
        5. Update global best if improved
        """
        leader_tour, leader_fitness, leader_idx = find_best_agent(
            self.population,
            self.fitness_values
        )
        
        for i in range(self.num_agents):
            if i == leader_idx:
                continue
            
            new_tour = hunt_update(
                self.population[i],
                leader_tour,
                self.swap_probability
            )
            
            new_fitness = calculate_tour_distance(
                new_tour,
                self.distance_matrix
            )
            
            self.population[i], self.fitness_values[i] = greedy_selection(
                self.population[i],
                new_tour,
                self.fitness_values[i],
                new_fitness
            )
        
        current_best_tour, current_best_fitness, _ = find_best_agent(
            self.population,
            self.fitness_values
        )
        
        if current_best_fitness < self.best_distance:
            self.best_tour = current_best_tour.copy()
            self.best_distance = current_best_fitness
        
        self.convergence_history.append(self.best_distance)
        self.diversity_history.append(get_population_diversity(self.population))
    
    def optimize(
        self,
        verbose: bool = True,
        print_interval: int = 50
    ) -> Tuple[List[int], float, List[float]]:
        """
        Run the BIOA optimization process.
        
        Args:
            verbose: Whether to print progress information
            print_interval: How often to print progress (iterations)
            
        Returns:
            Tuple of (best_tour, best_distance, convergence_history)
        """
        self._start_time = time.time()
        
        self._initialize()
        
        if verbose:
            print(f"\n{'='*60}")
            print("BIOA Optimization Started")
            print(f"{'='*60}")
            print(f"Cities: {self.num_cities}")
            print(f"Agents: {self.num_agents}")
            print(f"Max Iterations: {self.max_iterations}")
            print(f"Swap Probability: {self.swap_probability}")
            print(f"Initial Best Distance: {self.best_distance:.2f} km")
            print(f"{'='*60}\n")
        
        for iteration in range(1, self.max_iterations + 1):
            self._iteration = iteration
            self._iteration_step()
            
            if verbose and iteration % print_interval == 0:
                stats = calculate_population_statistics(self.fitness_values)
                diversity = self.diversity_history[-1]
                print(
                    f"Iteration {iteration:4d} | "
                    f"Best: {self.best_distance:8.2f} km | "
                    f"Mean: {stats['mean']:8.2f} km | "
                    f"Diversity: {diversity:.3f}"
                )
        
        self._end_time = time.time()
        
        if verbose:
            elapsed = self._end_time - self._start_time
            print(f"\n{'='*60}")
            print("BIOA Optimization Complete")
            print(f"{'='*60}")
            print(f"Final Best Distance: {self.best_distance:.2f} km")
            print(f"Execution Time: {elapsed:.4f} seconds")
            print(f"{'='*60}\n")
        
        return self.best_tour, self.best_distance, self.convergence_history
    
    def get_results(self) -> dict:
        """
        Get comprehensive results of the optimization.
        
        Returns:
            Dictionary containing all results and statistics
        """
        elapsed = (self._end_time - self._start_time) if self._end_time else 0
        
        return {
            "best_tour": self.best_tour,
            "best_distance": self.best_distance,
            "execution_time": elapsed,
            "num_cities": self.num_cities,
            "num_agents": self.num_agents,
            "max_iterations": self.max_iterations,
            "swap_probability": self.swap_probability,
            "initial_distance": self.convergence_history[0] if self.convergence_history else None,
            "improvement": (
                self.convergence_history[0] - self.best_distance
                if self.convergence_history else 0
            ),
            "improvement_percent": (
                ((self.convergence_history[0] - self.best_distance) / 
                 self.convergence_history[0] * 100)
                if self.convergence_history and self.convergence_history[0] > 0 else 0
            ),
            "convergence_history": self.convergence_history,
            "final_diversity": self.diversity_history[-1] if self.diversity_history else 0,
        }
    
    def get_tour_cities(self, cities: list) -> list:
        """
        Get the city names/objects in tour order.
        
        Args:
            cities: List of city objects/names
            
        Returns:
            Cities in optimized tour order
        """
        return [cities[i] for i in self.best_tour]
