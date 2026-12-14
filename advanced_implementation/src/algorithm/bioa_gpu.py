"""
GPU-Accelerated Beagle-Inspired Optimization Algorithm for TSP.

This module extends the base BIOA with optional GPU acceleration
for large-scale TSP instances.

=============================================================================
WHEN TO USE GPU-ACCELERATED BIOA
=============================================================================

Use GPU version when:
- Number of cities > 50
- Population size > 100
- Running many iterations (>500)
- Benchmarking/comparing algorithms

Use CPU version when:
- Small problems (< 30 cities)
- Quick experiments
- No GPU available

The hybrid approach automatically selects the best backend.

=============================================================================
"""

from typing import List, Tuple, Optional
import random
import time
import numpy as np

from .operators import hunt_update, greedy_selection
from .population import initialize_population, get_population_diversity
from ..evaluation.fitness import calculate_tour_distance
from ..cuda.gpu_utils import is_gpu_available, should_use_gpu, print_gpu_status
from ..cuda.accelerated_fitness import BatchFitnessEvaluator, evaluate_population_gpu


class BIOA_GPU:
    """
    GPU-Accelerated Beagle-Inspired Optimization Algorithm for TSP.
    
    This class extends the base BIOA with:
    1. Automatic CPU/GPU selection based on problem size
    2. Cached GPU memory for distance matrix
    3. Batch fitness evaluation on GPU
    
    The hunt_update operation remains on CPU as it has sequential
    dependencies that are difficult to parallelize efficiently.
    
    Attributes:
        distance_matrix: Precomputed NxN distance matrix
        num_agents: Population size
        max_iterations: Maximum iterations
        swap_probability: Hunt update swap probability
        use_gpu: Whether GPU acceleration is enabled
    """
    
    def __init__(
        self,
        distance_matrix: np.ndarray,
        num_agents: int = 20,
        max_iterations: int = 200,
        swap_probability: float = 0.2,
        random_seed: Optional[int] = None,
        force_gpu: bool = False,
        verbose_gpu: bool = True
    ):
        """
        Initialize GPU-accelerated BIOA optimizer.
        
        Args:
            distance_matrix: Precomputed distance matrix
            num_agents: Population size
            max_iterations: Maximum iterations
            swap_probability: Swap probability in hunt_update
            random_seed: Random seed for reproducibility
            force_gpu: Force GPU usage regardless of problem size
            verbose_gpu: Print GPU status information
        """
        self.distance_matrix = distance_matrix
        self.num_cities = distance_matrix.shape[0]
        self.num_agents = num_agents
        self.max_iterations = max_iterations
        self.swap_probability = swap_probability
        self.random_seed = random_seed
        
        # Determine if GPU should be used
        self.use_gpu = force_gpu or (
            should_use_gpu("distance_matrix", self.num_cities) or
            should_use_gpu("population", self.num_agents)
        )
        self.use_gpu = self.use_gpu and is_gpu_available()
        
        if verbose_gpu:
            if self.use_gpu:
                print(f"[GPU] Acceleration ENABLED for {self.num_cities} cities, {self.num_agents} agents")
            else:
                print(f"[CPU] Using CPU for {self.num_cities} cities, {self.num_agents} agents")
        
        # Initialize fitness evaluator (with GPU caching if enabled)
        self._fitness_evaluator = BatchFitnessEvaluator(
            distance_matrix, 
            force_gpu=self.use_gpu
        )
        
        # State variables
        self.population: List[List[int]] = []
        self.fitness_values: List[float] = []
        self.best_tour: List[int] = []
        self.best_distance: float = float('inf')
        self.convergence_history: List[float] = []
        self.diversity_history: List[float] = []
        
        self._iteration = 0
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None
        self._gpu_time: float = 0.0
        self._cpu_time: float = 0.0
    
    def _initialize(self) -> None:
        """Initialize population and evaluate initial fitness."""
        if self.random_seed is not None:
            random.seed(self.random_seed)
            np.random.seed(self.random_seed)
        
        self.population = initialize_population(
            self.num_cities,
            self.num_agents,
            self.random_seed
        )
        
        # Use GPU-accelerated fitness evaluation if enabled
        t0 = time.perf_counter()
        self.fitness_values = self._fitness_evaluator.evaluate(self.population)
        self._gpu_time += time.perf_counter() - t0
        
        best_idx = np.argmin(self.fitness_values)
        self.best_tour = self.population[best_idx].copy()
        self.best_distance = self.fitness_values[best_idx]
        
        self.convergence_history = [self.best_distance]
        self.diversity_history = [get_population_diversity(self.population)]
    
    def _iteration_step(self) -> None:
        """Perform one iteration of BIOA with GPU acceleration."""
        # Find leader (CPU - simple operation)
        best_idx = np.argmin(self.fitness_values)
        leader_tour = self.population[best_idx]
        
        # Hunt update for all followers (CPU - sequential dependencies)
        t0 = time.perf_counter()
        new_tours = []
        for i in range(self.num_agents):
            if i == best_idx:
                new_tours.append(self.population[i])
            else:
                new_tour = hunt_update(
                    self.population[i],
                    leader_tour,
                    self.swap_probability
                )
                new_tours.append(new_tour)
        self._cpu_time += time.perf_counter() - t0
        
        # Batch fitness evaluation (GPU if enabled)
        t0 = time.perf_counter()
        new_fitness_values = self._fitness_evaluator.evaluate(new_tours)
        self._gpu_time += time.perf_counter() - t0
        
        # Greedy selection (CPU - simple comparisons)
        for i in range(self.num_agents):
            if i == best_idx:
                continue
            if new_fitness_values[i] < self.fitness_values[i]:
                self.population[i] = new_tours[i]
                self.fitness_values[i] = new_fitness_values[i]
        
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
        Run GPU-accelerated BIOA optimization.
        
        Args:
            verbose: Print progress information
            print_interval: Iterations between progress prints
            
        Returns:
            Tuple of (best_tour, best_distance, convergence_history)
        """
        self._start_time = time.time()
        self._gpu_time = 0.0
        self._cpu_time = 0.0
        
        self._initialize()
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"BIOA-GPU Optimization Started")
            print(f"{'='*60}")
            print(f"Cities: {self.num_cities}")
            print(f"Agents: {self.num_agents}")
            print(f"GPU Enabled: {self.use_gpu}")
            print(f"Initial Best: {self.best_distance:.2f} km")
            print(f"{'='*60}\n")
        
        for iteration in range(1, self.max_iterations + 1):
            self._iteration = iteration
            self._iteration_step()
            
            if verbose and iteration % print_interval == 0:
                print(
                    f"Iter {iteration:4d} | "
                    f"Best: {self.best_distance:8.2f} km | "
                    f"Diversity: {self.diversity_history[-1]:.3f}"
                )
        
        self._end_time = time.time()
        
        if verbose:
            elapsed = self._end_time - self._start_time
            print(f"\n{'='*60}")
            print(f"BIOA-GPU Optimization Complete")
            print(f"{'='*60}")
            print(f"Final Best: {self.best_distance:.2f} km")
            print(f"Total Time: {elapsed:.4f}s")
            if self.use_gpu:
                print(f"  GPU Time: {self._gpu_time:.4f}s ({self._gpu_time/elapsed*100:.1f}%)")
                print(f"  CPU Time: {self._cpu_time:.4f}s ({self._cpu_time/elapsed*100:.1f}%)")
            print(f"{'='*60}\n")
        
        return self.best_tour, self.best_distance, self.convergence_history
    
    def get_results(self) -> dict:
        """Get comprehensive results including GPU statistics."""
        elapsed = (self._end_time - self._start_time) if self._end_time else 0
        
        return {
            "best_tour": self.best_tour,
            "best_distance": self.best_distance,
            "execution_time": elapsed,
            "gpu_enabled": self.use_gpu,
            "gpu_time": self._gpu_time,
            "cpu_time": self._cpu_time,
            "num_cities": self.num_cities,
            "num_agents": self.num_agents,
            "max_iterations": self.max_iterations,
            "initial_distance": self.convergence_history[0] if self.convergence_history else None,
            "improvement_percent": (
                ((self.convergence_history[0] - self.best_distance) / 
                 self.convergence_history[0] * 100)
                if self.convergence_history and self.convergence_history[0] > 0 else 0
            ),
            "convergence_history": self.convergence_history,
        }
