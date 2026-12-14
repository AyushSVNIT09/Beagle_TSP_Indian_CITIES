"""
BIOA operators for TSP optimization.

This module implements the core operators of the Beagle-Inspired
Optimization Algorithm, particularly the hunt_update mechanism
that simulates cooperative hunting behavior.
"""

from typing import List
import random


def hunt_update(
    follower: List[int], 
    leader: List[int], 
    swap_probability: float
) -> List[int]:
    """
    Apply the hunt update mechanism to modify a follower's tour.
    
    This is the core innovation of BIOA. The follower partially imitates
    the leader's tour by probabilistically swapping elements to match
    the leader's configuration. This simulates how beagles in a pack
    adjust their positions based on the most successful hunter.
    
    The mechanism:
    1. For each position i in the tour
    2. With probability swap_probability:
       - Find where the leader's city at position i is located in follower
       - Swap the follower's cities to partially match the leader
    
    This creates a balance between:
    - Exploitation: Following the leader's successful pattern
    - Exploration: Maintaining diversity through probabilistic updates
    
    Args:
        follower: The follower's current tour (list of city indices)
        leader: The leader's tour (best solution)
        swap_probability: Probability of swap at each position (0.0 to 1.0)
        
    Returns:
        Modified follower tour (new list, original unchanged)
        
    Example:
        leader   = [0, 1, 2, 3, 4]
        follower = [0, 3, 1, 4, 2]
        
        At position 1: leader has city 1, follower has city 3
        If swap triggered: find city 1 in follower (at position 2)
        Swap positions 1 and 2 in follower: [0, 1, 3, 4, 2]
        
        This gradually aligns follower with leader while maintaining
        valid permutation structure.
    """
    new_tour = follower.copy()
    n = len(new_tour)
    
    for i in range(n):
        if random.random() < swap_probability:
            leader_city = leader[i]
            
            follower_pos = new_tour.index(leader_city)
            
            if follower_pos != i:
                new_tour[i], new_tour[follower_pos] = new_tour[follower_pos], new_tour[i]
    
    return new_tour


def random_swap(tour: List[int]) -> List[int]:
    """
    Perform a random swap of two cities in the tour.
    
    This can be used for additional exploration/mutation.
    
    Args:
        tour: Current tour
        
    Returns:
        New tour with two random positions swapped
    """
    new_tour = tour.copy()
    n = len(new_tour)
    
    i, j = random.sample(range(n), 2)
    new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
    
    return new_tour


def two_opt_swap(tour: List[int], i: int, j: int) -> List[int]:
    """
    Perform a 2-opt swap on the tour.
    
    Reverses the segment between positions i and j.
    This is a classic local search operator for TSP.
    
    Args:
        tour: Current tour
        i: Start position of segment to reverse
        j: End position of segment to reverse
        
    Returns:
        New tour with segment reversed
    """
    new_tour = tour.copy()
    new_tour[i:j+1] = reversed(new_tour[i:j+1])
    return new_tour


def insertion_move(tour: List[int], from_pos: int, to_pos: int) -> List[int]:
    """
    Move a city from one position to another.
    
    Args:
        tour: Current tour
        from_pos: Position to remove city from
        to_pos: Position to insert city at
        
    Returns:
        New tour with city moved
    """
    new_tour = tour.copy()
    city = new_tour.pop(from_pos)
    new_tour.insert(to_pos, city)
    return new_tour


def greedy_selection(
    old_tour: List[int],
    new_tour: List[int],
    old_fitness: float,
    new_fitness: float
) -> tuple:
    """
    Greedy selection: keep the better tour.
    
    Args:
        old_tour: Previous tour
        new_tour: Candidate new tour
        old_fitness: Fitness of old tour
        new_fitness: Fitness of new tour
        
    Returns:
        Tuple of (selected_tour, selected_fitness)
    """
    if new_fitness < old_fitness:
        return new_tour, new_fitness
    return old_tour, old_fitness


def calculate_swap_distance(
    tour1: List[int], 
    tour2: List[int]
) -> int:
    """
    Calculate the number of swaps needed to transform tour1 into tour2.
    
    This measures how different two tours are.
    
    Args:
        tour1: First tour
        tour2: Second tour
        
    Returns:
        Number of positions where tours differ
    """
    return sum(1 for a, b in zip(tour1, tour2) if a != b)
