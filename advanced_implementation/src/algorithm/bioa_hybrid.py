"""
Hybrid BIOA with 2-opt Local Search (H-BIOA) for TSP.

This module implements a hybrid algorithm combining:
1. BIOA for global exploration
2. 2-opt local search for local exploitation

The 2-opt operator is one of the most effective local search
methods for TSP, reversing segments to eliminate crossing edges.
"""

from typing import List, Tuple, Optional
import random
import time
import numpy as np

from .operators import hunt_update, greedy_selection
from .population import initialize_population, get_population_diversity
from ..evaluation.fitness import calculate_tour_distance


class HybridBIOA:
    """
    Hybrid BIOA with 2-opt Local Search.
    
    Strategy:
    1. Run standard BIOA iteration (global search)
    2. Apply 2-opt to top K solutions (local search)
    3. This combines exploration and exploitation effectively
    
    2-opt works by:
    - Selecting two edges in the tour
    - Reversing the segment between them
    - If this reduces distance, keep the change
    - Repeat until no improvement
    """
    
    def __init__(
        self,
        distance_matrix: np.ndarray,
        num_agents: int = 20,
        max_iterations: int = 200,
        swap_probability: float = 0.1,
        random_seed: Optional[int] = None,
        # Hybrid parameters
        local_search_frequency: int = 5,  # Apply every N iterations
        local_search_top_k: float = 0.2,  # Apply to top K% of population
        two_opt_max_iterations: int = 100  # Max 2-opt iterations per tour
    ):
        """
        Initialize Hybrid BIOA.
        
        Args:
            distance_matrix: Precomputed distance matrix
            num_agents: Population size
            max_iterations: Maximum iterations
            swap_probability: Hunt update swap probability
            random_seed: Random seed
            local_search_frequency: Apply local search every N iterations
            local_search_top_k: Fraction of population to apply local search
            two_opt_max_iterations: Maximum 2-opt iterations
        """
        self.distance_matrix = distance_matrix
        self.num_cities = distance_matrix.shape[0]
        self.num_agents = num_agents
        self.max_iterations = max_iterations
        self.swap_probability = swap_probability
        self.random_seed = random_seed
        
        # Hybrid parameters
        self.local_search_frequency = local_search_frequency
        self.local_search_top_k = local_search_top_k
        self.two_opt_max_iterations = two_opt_max_iterations
        
        # State
        self.population: List[List[int]] = []
        self.fitness_values: List[float] = []
        self.best_tour: List[int] = []
        self.best_distance: float = float('inf')
        self.convergence_history: List[float] = []
        self.diversity_history: List[float] = []
        
        # Statistics
        self.two_opt_improvements: int = 0
        self.total_two_opt_calls: int = 0
        
        self._iteration = 0
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None
    
    def _two_opt_gain(self, tour: List[int], i: int, j: int) -> float:
        """
        Calculate the gain from a 2-opt swap.
        
        2-opt reverses the segment tour[i+1:j+1].
        
        Before: ... - tour[i] - tour[i+1] - ... - tour[j] - tour[j+1] - ...
        After:  ... - tour[i] - tour[j]   - ... - tour[i+1] - tour[j+1] - ...
        
        Gain = (old edges) - (new edges)
             = d[i,i+1] + d[j,j+1] - d[i,j] - d[i+1,j+1]
        
        Positive gain means improvement.
        """
        n = len(tour)
        
        # Handle wraparound
        i1 = tour[i]
        i2 = tour[i + 1]
        j1 = tour[j]
        j2 = tour[(j + 1) % n]
        
        # Old edges
        old_dist = self.distance_matrix[i1, i2] + self.distance_matrix[j1, j2]
        
        # New edges after reversal
        new_dist = self.distance_matrix[i1, j1] + self.distance_matrix[i2, j2]
        
        return old_dist - new_dist
    
    def _two_opt(self, tour: List[int]) -> Tuple[List[int], bool]:
        """
        Apply 2-opt local search to a tour.
        
        Repeatedly finds and applies improving 2-opt moves
        until no improvement is found or max iterations reached.
        
        Args:
            tour: Input tour
            
        Returns:
            Tuple of (improved_tour, was_improved)
        """
        tour = tour.copy()
        n = len(tour)
        improved = False
        iterations = 0
        
        while iterations < self.two_opt_max_iterations:
            best_gain = 0
            best_i, best_j = -1, -1
            
            # Find best 2-opt move
            for i in range(n - 2):
                for j in range(i + 2, n):
                    # Skip if j is adjacent to i (would be no-op)
                    if j == i + 1:
                        continue
                    # Skip if i=0 and j=n-1 (also adjacent in cycle)
                    if i == 0 and j == n - 1:
                        continue
                    
                    gain = self._two_opt_gain(tour, i, j)
                    if gain > best_gain:
                        best_gain = gain
                        best_i, best_j = i, j
            
            # Apply best move if found
            if best_gain > 0:
                # Reverse segment from i+1 to j
                tour[best_i + 1:best_j + 1] = reversed(tour[best_i + 1:best_j + 1])
                improved = True
                iterations += 1
            else:
                break  # No improvement found
        
        return tour, improved
    
    def _apply_local_search(self) -> None:
        """Apply 2-opt to top K solutions in population."""
        k = max(1, int(self.num_agents * self.local_search_top_k))
        sorted_indices = np.argsort(self.fitness_values)
        
        for idx in sorted_indices[:k]:
            self.total_two_opt_calls += 1
            
            improved_tour, was_improved = self._two_opt(self.population[idx])
            
            if was_improved:
                improved_fitness = calculate_tour_distance(
                    improved_tour, self.distance_matrix
                )
                
                if improved_fitness < self.fitness_values[idx]:
                    self.population[idx] = improved_tour
                    self.fitness_values[idx] = improved_fitness
                    self.two_opt_improvements += 1
                    
                    # Update global best if needed
                    if improved_fitness < self.best_distance:
                        self.best_tour = improved_tour.copy()
                        self.best_distance = improved_fitness
    
    def _initialize(self) -> None:
        """Initialize population."""
        if self.random_seed is not None:
            random.seed(self.random_seed)
            np.random.seed(self.random_seed)
        
        self.population = initialize_population(
            self.num_cities,
            self.num_agents,
            self.random_seed
        )
        
        self.fitness_values = [
            calculate_tour_distance(tour, self.distance_matrix)
            for tour in self.population
        ]
        
        best_idx = np.argmin(self.fitness_values)
        self.best_tour = self.population[best_idx].copy()
        self.best_distance = self.fitness_values[best_idx]
        
        self.convergence_history = [self.best_distance]
        self.diversity_history = [get_population_diversity(self.population)]
    
    def _iteration_step(self) -> None:
        """Perform one hybrid iteration."""
        # Standard BIOA: Hunt update
        best_idx = np.argmin(self.fitness_values)
        leader_tour = self.population[best_idx]
        
        for i in range(self.num_agents):
            if i == best_idx:
                continue
            
            new_tour = hunt_update(
                self.population[i],
                leader_tour,
                self.swap_probability
            )
            
            new_fitness = calculate_tour_distance(new_tour, self.distance_matrix)
            
            if new_fitness < self.fitness_values[i]:
                self.population[i] = new_tour
                self.fitness_values[i] = new_fitness
        
        # Apply local search periodically
        if self._iteration % self.local_search_frequency == 0:
            self._apply_local_search()
        
        # Update global best
        current_best_idx = np.argmin(self.fitness_values)
        if self.fitness_values[current_best_idx] < self.best_distance:
            self.best_tour = self.population[current_best_idx].copy()
            self.best_distance = self.fitness_values[current_best_idx]
        
        self.convergence_history.append(self.best_distance)
        self.diversity_history.append(get_population_diversity(self.population))
    
    def optimize(
        self,
        verbose: bool = True,
        print_interval: int = 50
    ) -> Tuple[List[int], float, List[float]]:
        """
        Run hybrid BIOA optimization.
        
        Returns:
            Tuple of (best_tour, best_distance, convergence_history)
        """
        self._start_time = time.time()
        self._initialize()
        
        # Apply initial local search to best solutions
        self._apply_local_search()
        
        if verbose:
            print(f"\n{'='*60}")
            print("Hybrid BIOA (with 2-opt) Optimization Started")
            print(f"{'='*60}")
            print(f"Cities: {self.num_cities}, Agents: {self.num_agents}")
            print(f"Local Search: Every {self.local_search_frequency} iters, Top {self.local_search_top_k*100:.0f}%")
            print(f"Initial Best: {self.best_distance:.2f} km")
            print(f"{'='*60}\n")
        
        for iteration in range(1, self.max_iterations + 1):
            self._iteration = iteration
            self._iteration_step()
            
            if verbose and iteration % print_interval == 0:
                diversity = self.diversity_history[-1]
                print(
                    f"Iter {iteration:4d} | "
                    f"Best: {self.best_distance:8.2f} km | "
                    f"Diversity: {diversity:.3f} | "
                    f"2-opt improvements: {self.two_opt_improvements}"
                )
        
        self._end_time = time.time()
        
        if verbose:
            elapsed = self._end_time - self._start_time
            print(f"\n{'='*60}")
            print("Hybrid BIOA Complete")
            print(f"{'='*60}")
            print(f"Final Best: {self.best_distance:.2f} km")
            print(f"Time: {elapsed:.4f}s")
            print(f"2-opt calls: {self.total_two_opt_calls}, Improvements: {self.two_opt_improvements}")
            print(f"{'='*60}\n")
        
        return self.best_tour, self.best_distance, self.convergence_history
    
    def get_results(self) -> dict:
        """Get comprehensive results."""
        elapsed = (self._end_time - self._start_time) if self._end_time else 0
        
        return {
            "best_tour": self.best_tour,
            "best_distance": self.best_distance,
            "execution_time": elapsed,
            "initial_distance": self.convergence_history[0] if self.convergence_history else None,
            "improvement_percent": (
                ((self.convergence_history[0] - self.best_distance) / 
                 self.convergence_history[0] * 100)
                if self.convergence_history and self.convergence_history[0] > 0 else 0
            ),
            "convergence_history": self.convergence_history,
            "two_opt_calls": self.total_two_opt_calls,
            "two_opt_improvements": self.two_opt_improvements,
        }
