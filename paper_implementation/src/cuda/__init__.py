"""
CUDA acceleration module for BIOA-TSP.

This module provides GPU-accelerated implementations that automatically
activate when problem size exceeds thresholds where GPU becomes beneficial.
"""

from .gpu_utils import is_gpu_available, get_gpu_info
from .accelerated_distance import compute_distance_matrix_gpu
from .accelerated_fitness import evaluate_population_gpu, BatchFitnessEvaluator

__all__ = [
    "is_gpu_available",
    "get_gpu_info", 
    "compute_distance_matrix_gpu",
    "evaluate_population_gpu",
    "BatchFitnessEvaluator"
]
