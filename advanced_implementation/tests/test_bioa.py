"""
Unit tests for BIOA algorithm.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import unittest

from src.algorithm.bioa import BIOA
from src.algorithm.operators import hunt_update, greedy_selection
from src.algorithm.population import initialize_population
from src.evaluation.fitness import calculate_tour_distance, is_valid_tour


class TestHuntUpdate(unittest.TestCase):
    """Tests for the hunt_update mechanism."""
    
    def test_hunt_update_returns_valid_tour(self):
        """Hunt update should always return a valid permutation."""
        leader = [0, 1, 2, 3, 4]
        follower = [4, 3, 2, 1, 0]
        
        result = hunt_update(follower, leader, swap_probability=0.5)
        
        self.assertEqual(len(result), 5)
        self.assertEqual(set(result), set(range(5)))
    
    def test_hunt_update_zero_probability(self):
        """With swap_probability=0, tour should remain unchanged."""
        leader = [0, 1, 2, 3, 4]
        follower = [4, 3, 2, 1, 0]
        
        result = hunt_update(follower, leader, swap_probability=0.0)
        
        self.assertEqual(result, follower)
    
    def test_hunt_update_preserves_original(self):
        """Hunt update should not modify the original tour."""
        leader = [0, 1, 2, 3, 4]
        follower = [4, 3, 2, 1, 0]
        original_follower = follower.copy()
        
        hunt_update(follower, leader, swap_probability=0.5)
        
        self.assertEqual(follower, original_follower)


class TestPopulation(unittest.TestCase):
    """Tests for population initialization."""
    
    def test_population_size(self):
        """Population should have correct number of agents."""
        pop = initialize_population(num_cities=10, num_agents=20, seed=42)
        self.assertEqual(len(pop), 20)
    
    def test_tour_validity(self):
        """Each tour should be a valid permutation."""
        pop = initialize_population(num_cities=10, num_agents=20, seed=42)
        
        for tour in pop:
            self.assertTrue(is_valid_tour(tour, 10))
    
    def test_reproducibility(self):
        """Same seed should produce same population."""
        pop1 = initialize_population(num_cities=10, num_agents=5, seed=42)
        pop2 = initialize_population(num_cities=10, num_agents=5, seed=42)
        
        self.assertEqual(pop1, pop2)


class TestFitness(unittest.TestCase):
    """Tests for fitness evaluation."""
    
    def setUp(self):
        """Create a simple distance matrix for testing."""
        self.distance_matrix = np.array([
            [0, 10, 20, 30],
            [10, 0, 15, 25],
            [20, 15, 0, 35],
            [30, 25, 35, 0]
        ])
    
    def test_tour_distance_calculation(self):
        """Test correct distance calculation."""
        tour = [0, 1, 2, 3]
        
        expected = 10 + 15 + 35 + 30
        result = calculate_tour_distance(tour, self.distance_matrix)
        
        self.assertEqual(result, expected)
    
    def test_tour_distance_different_order(self):
        """Different tour order should give different distance."""
        asymmetric_matrix = np.array([
            [0, 10, 50, 30],
            [10, 0, 15, 25],
            [50, 15, 0, 5],
            [30, 25, 5, 0]
        ])
        tour1 = [0, 1, 2, 3]
        tour2 = [0, 2, 1, 3]
        
        dist1 = calculate_tour_distance(tour1, asymmetric_matrix)
        dist2 = calculate_tour_distance(tour2, asymmetric_matrix)
        
        self.assertNotEqual(dist1, dist2)


class TestBIOA(unittest.TestCase):
    """Tests for the main BIOA class."""
    
    def setUp(self):
        """Create a simple distance matrix."""
        self.distance_matrix = np.array([
            [0, 10, 20, 30, 25],
            [10, 0, 15, 25, 20],
            [20, 15, 0, 35, 30],
            [30, 25, 35, 0, 15],
            [25, 20, 30, 15, 0]
        ])
    
    def test_bioa_initialization(self):
        """BIOA should initialize correctly."""
        bioa = BIOA(
            distance_matrix=self.distance_matrix,
            num_agents=10,
            max_iterations=50,
            random_seed=42
        )
        
        self.assertEqual(bioa.num_cities, 5)
        self.assertEqual(bioa.num_agents, 10)
    
    def test_bioa_optimization(self):
        """BIOA should improve the solution."""
        bioa = BIOA(
            distance_matrix=self.distance_matrix,
            num_agents=10,
            max_iterations=100,
            random_seed=42
        )
        
        best_tour, best_distance, history = bioa.optimize(verbose=False)
        
        self.assertTrue(is_valid_tour(best_tour, 5))
        self.assertLessEqual(best_distance, history[0])
    
    def test_bioa_convergence_history(self):
        """Convergence history should be non-increasing."""
        bioa = BIOA(
            distance_matrix=self.distance_matrix,
            num_agents=10,
            max_iterations=50,
            random_seed=42
        )
        
        _, _, history = bioa.optimize(verbose=False)
        
        for i in range(1, len(history)):
            self.assertLessEqual(history[i], history[i-1])


class TestGreedySelection(unittest.TestCase):
    """Tests for greedy selection."""
    
    def test_selects_better_tour(self):
        """Should select tour with lower fitness."""
        old_tour = [0, 1, 2, 3]
        new_tour = [0, 2, 1, 3]
        
        selected, fitness = greedy_selection(old_tour, new_tour, 100, 80)
        
        self.assertEqual(selected, new_tour)
        self.assertEqual(fitness, 80)
    
    def test_keeps_old_if_worse(self):
        """Should keep old tour if new is worse."""
        old_tour = [0, 1, 2, 3]
        new_tour = [0, 2, 1, 3]
        
        selected, fitness = greedy_selection(old_tour, new_tour, 80, 100)
        
        self.assertEqual(selected, old_tour)
        self.assertEqual(fitness, 80)


if __name__ == "__main__":
    unittest.main()
