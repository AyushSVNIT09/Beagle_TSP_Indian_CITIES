"""
Adaptive Beagle-Inspired Optimization Algorithm (A-BIOA) for TSP.

This module implements an enhanced version of BIOA with:
1. Adaptive swap probability based on diversity
2. Diversity-based restart mechanism
3. Improved selection with simulated annealing acceptance
4. Early stopping with stagnation detection

These improvements address the limitations of the original BIOA.
"""

from typing import List, Tuple, Optional
import random
import time
import math
import numpy as np

from .operators import hunt_update, greedy_selection
from .population import initialize_population, get_population_diversity
from ..evaluation.fitness import calculate_tour_distance


class AdaptiveBIOA:
    """
    Adaptive Beagle-Inspired Optimization Algorithm.
    
    Improvements over base BIOA:
    1. Adaptive swap_probability based on population diversity
    2. Restart mechanism when diversity falls too low
    3. Simulated annealing-style acceptance for escaping local optima
    4. Early stopping when converged
    """
    
    def __init__(
        self,
        distance_matrix: np.ndarray,
        num_agents: int = 20,
        max_iterations: int = 200,
        base_swap_probability: float = 0.1,  # Lower default
        random_seed: Optional[int] = None,
        # Adaptive parameters
        min_diversity: float = 0.05,
        restart_threshold: float = 0.02,
        initial_temperature: float = 100.0,
        cooling_rate: float = 0.99,
        patience: int = 50,
        min_improvement: float = 0.001
    ):
        """
        Initialize Adaptive BIOA.
        
        Args:
            distance_matrix: Precomputed distance matrix
            num_agents: Population size
            max_iterations: Maximum iterations
            base_swap_probability: Base swap probability (adaptive)
            random_seed: Random seed
            min_diversity: Minimum diversity before restart
            restart_threshold: Stagnation threshold for restart
            initial_temperature: SA initial temperature
            cooling_rate: SA cooling rate
            patience: Iterations without improvement before early stop
            min_improvement: Minimum improvement to continue
        """
        self.distance_matrix = distance_matrix
        self.num_cities = distance_matrix.shape[0]
        self.num_agents = num_agents
        self.max_iterations = max_iterations
        self.base_swap_probability = base_swap_probability
        self.random_seed = random_seed
        
        # Adaptive parameters
        self.min_diversity = min_diversity
        self.restart_threshold = restart_threshold
        self.temperature = initial_temperature
        self.initial_temperature = initial_temperature
        self.cooling_rate = cooling_rate
        self.patience = patience
        self.min_improvement = min_improvement
        
        # State
        self.population: List[List[int]] = []
        self.fitness_values: List[float] = []
        self.best_tour: List[int] = []
        self.best_distance: float = float('inf')
        self.convergence_history: List[float] = []
        self.diversity_history: List[float] = []
        self.swap_prob_history: List[float] = []
        self.restart_count: int = 0
        
        self._iteration = 0
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None
        self._stagnation_counter = 0
    
    def _adaptive_swap_probability(self) -> float:
        """
        Calculate adaptive swap probability based on current state.
        
        Strategy:
        - High diversity → lower swap_prob (more exploration)
        - Low diversity → higher swap_prob (more exploitation)
        - Late iterations → higher swap_prob (intensification)
        """
        if not self.diversity_history:
            return self.base_swap_probability
        
        diversity = self.diversity_history[-1]
        progress = self._iteration / self.max_iterations
        
        # Base adjustment
        if diversity > 0.5:
            # High diversity: explore
            swap_prob = self.base_swap_probability
        elif diversity > 0.2:
            # Medium diversity: balanced
            swap_prob = self.base_swap_probability + 0.1 * (0.5 - diversity)
        else:
            # Low diversity: exploit more
            swap_prob = self.base_swap_probability + 0.15
        
        # Progress adjustment (intensify later)
        swap_prob += 0.05 * progress
        
        return min(0.4, max(0.05, swap_prob))
    
    def _should_accept(self, old_fitness: float, new_fitness: float) -> bool:
        """
        Decide whether to accept a new solution.
        
        Uses simulated annealing-style acceptance:
        - Always accept if better
        - Probabilistically accept if worse (based on temperature)
        """
        if new_fitness < old_fitness:
            return True
        
        # Probabilistic acceptance for worse solutions
        delta = new_fitness - old_fitness
        acceptance_prob = math.exp(-delta / self.temperature)
        
        return random.random() < acceptance_prob
    
    def _check_restart(self) -> bool:
        """
        Check if population should be restarted.
        
        Restart conditions:
        1. Diversity falls below threshold
        2. No improvement for many iterations
        """
        if not self.diversity_history:
            return False
        
        diversity = self.diversity_history[-1]
        
        # Check diversity
        if diversity < self.min_diversity:
            return True
        
        # Check stagnation
        if len(self.convergence_history) >= self.patience:
            recent = self.convergence_history[-self.patience:]
            improvement = (recent[0] - recent[-1]) / recent[0] if recent[0] > 0 else 0
            if improvement < self.restart_threshold:
                return True
        
        return False
    
    def _restart_population(self) -> None:
        """
        Restart population while keeping best solutions.
        """
        self.restart_count += 1
        
        # Keep top 20%
        keep_count = max(2, self.num_agents // 5)
        sorted_indices = np.argsort(self.fitness_values)
        
        # Regenerate rest
        for i in range(keep_count, self.num_agents):
            idx = sorted_indices[i]
            self.population[idx] = list(np.random.permutation(self.num_cities))
            self.fitness_values[idx] = calculate_tour_distance(
                self.population[idx], self.distance_matrix
            )
        
        # Reset temperature
        self.temperature = self.initial_temperature * 0.5
    
    def _check_early_stop(self) -> bool:
        """Check if optimization should stop early."""
        if len(self.convergence_history) < self.patience:
            return False
        
        recent = self.convergence_history[-self.patience:]
        improvement = (recent[0] - recent[-1]) / recent[0] if recent[0] > 0 else 0
        
        return improvement < self.min_improvement
    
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
        self.swap_prob_history = [self.base_swap_probability]
    
    def _iteration_step(self) -> None:
        """Perform one iteration with adaptive mechanisms."""
        # Get adaptive swap probability
        swap_prob = self._adaptive_swap_probability()
        self.swap_prob_history.append(swap_prob)
        
        # Find leader
        best_idx = np.argmin(self.fitness_values)
        leader_tour = self.population[best_idx]
        
        # Update followers
        for i in range(self.num_agents):
            if i == best_idx:
                continue
            
            new_tour = hunt_update(
                self.population[i],
                leader_tour,
                swap_prob
            )
            
            new_fitness = calculate_tour_distance(new_tour, self.distance_matrix)
            
            # Adaptive acceptance (SA-style)
            if self._should_accept(self.fitness_values[i], new_fitness):
                self.population[i] = new_tour
                self.fitness_values[i] = new_fitness
        
        # Update global best
        current_best_idx = np.argmin(self.fitness_values)
        if self.fitness_values[current_best_idx] < self.best_distance:
            self.best_tour = self.population[current_best_idx].copy()
            self.best_distance = self.fitness_values[current_best_idx]
            self._stagnation_counter = 0
        else:
            self._stagnation_counter += 1
        
        # Cool temperature
        self.temperature *= self.cooling_rate
        
        # Record history
        self.convergence_history.append(self.best_distance)
        self.diversity_history.append(get_population_diversity(self.population))
        
        # Check restart
        if self._check_restart():
            self._restart_population()
    
    def optimize(
        self,
        verbose: bool = True,
        print_interval: int = 50
    ) -> Tuple[List[int], float, List[float]]:
        """
        Run adaptive BIOA optimization.
        
        Returns:
            Tuple of (best_tour, best_distance, convergence_history)
        """
        self._start_time = time.time()
        self._initialize()
        
        if verbose:
            print(f"\n{'='*60}")
            print("Adaptive BIOA Optimization Started")
            print(f"{'='*60}")
            print(f"Cities: {self.num_cities}, Agents: {self.num_agents}")
            print(f"Initial Best: {self.best_distance:.2f} km")
            print(f"{'='*60}\n")
        
        for iteration in range(1, self.max_iterations + 1):
            self._iteration = iteration
            self._iteration_step()
            
            if verbose and iteration % print_interval == 0:
                swap_prob = self.swap_prob_history[-1]
                diversity = self.diversity_history[-1]
                print(
                    f"Iter {iteration:4d} | "
                    f"Best: {self.best_distance:8.2f} km | "
                    f"Diversity: {diversity:.3f} | "
                    f"SwapProb: {swap_prob:.3f} | "
                    f"Restarts: {self.restart_count}"
                )
            
            # Early stopping
            if self._check_early_stop():
                if verbose:
                    print(f"\nEarly stopping at iteration {iteration} (converged)")
                break
        
        self._end_time = time.time()
        
        if verbose:
            elapsed = self._end_time - self._start_time
            print(f"\n{'='*60}")
            print("Adaptive BIOA Complete")
            print(f"{'='*60}")
            print(f"Final Best: {self.best_distance:.2f} km")
            print(f"Time: {elapsed:.4f}s, Restarts: {self.restart_count}")
            print(f"{'='*60}\n")
        
        return self.best_tour, self.best_distance, self.convergence_history
    
    def get_results(self) -> dict:
        """Get comprehensive results."""
        elapsed = (self._end_time - self._start_time) if self._end_time else 0
        
        return {
            "best_tour": self.best_tour,
            "best_distance": self.best_distance,
            "execution_time": elapsed,
            "iterations_run": self._iteration,
            "restart_count": self.restart_count,
            "initial_distance": self.convergence_history[0] if self.convergence_history else None,
            "improvement_percent": (
                ((self.convergence_history[0] - self.best_distance) / 
                 self.convergence_history[0] * 100)
                if self.convergence_history and self.convergence_history[0] > 0 else 0
            ),
            "convergence_history": self.convergence_history,
            "diversity_history": self.diversity_history,
            "swap_prob_history": self.swap_prob_history,
        }
