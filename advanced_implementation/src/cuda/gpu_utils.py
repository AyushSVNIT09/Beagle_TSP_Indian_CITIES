"""
GPU utility functions for BIOA-TSP.

This module provides utilities to detect GPU availability and
manage CPU/GPU computation switching.
"""

import os
from typing import Optional, Dict, Any
from dataclasses import dataclass

# Try to import GPU libraries
GPU_BACKEND = None
try:
    import cupy as cp
    GPU_BACKEND = "cupy"
except ImportError:
    pass

if GPU_BACKEND is None:
    try:
        from numba import cuda
        if cuda.is_available():
            GPU_BACKEND = "numba"
    except ImportError:
        pass

if GPU_BACKEND is None:
    try:
        import torch
        if torch.cuda.is_available():
            GPU_BACKEND = "torch"
    except ImportError:
        pass


@dataclass
class GPUInfo:
    """Information about available GPU."""
    available: bool
    backend: Optional[str]
    device_name: Optional[str]
    memory_total: Optional[int]  # bytes
    memory_free: Optional[int]   # bytes
    compute_capability: Optional[str]


def is_gpu_available() -> bool:
    """Check if any GPU backend is available."""
    return GPU_BACKEND is not None


def get_gpu_info() -> GPUInfo:
    """
    Get detailed information about available GPU.
    
    Returns:
        GPUInfo dataclass with GPU details
    """
    if GPU_BACKEND is None:
        return GPUInfo(
            available=False,
            backend=None,
            device_name=None,
            memory_total=None,
            memory_free=None,
            compute_capability=None
        )
    
    info = GPUInfo(
        available=True,
        backend=GPU_BACKEND,
        device_name=None,
        memory_total=None,
        memory_free=None,
        compute_capability=None
    )
    
    try:
        if GPU_BACKEND == "cupy":
            import cupy as cp
            device = cp.cuda.Device()
            info.device_name = device.attributes["DeviceName"] if hasattr(device, "attributes") else "CUDA Device"
            mem_info = device.mem_info
            info.memory_free = mem_info[0]
            info.memory_total = mem_info[1]
            
        elif GPU_BACKEND == "numba":
            from numba import cuda
            device = cuda.get_current_device()
            info.device_name = device.name
            cc = device.compute_capability
            info.compute_capability = f"{cc[0]}.{cc[1]}"
            
        elif GPU_BACKEND == "torch":
            import torch
            info.device_name = torch.cuda.get_device_name(0)
            info.memory_total = torch.cuda.get_device_properties(0).total_memory
            info.memory_free = torch.cuda.memory_reserved(0) - torch.cuda.memory_allocated(0)
            
    except Exception as e:
        print(f"Warning: Could not get full GPU info: {e}")
    
    return info


def print_gpu_status():
    """Print GPU availability status."""
    info = get_gpu_info()
    
    print("\n" + "=" * 50)
    print("GPU Status")
    print("=" * 50)
    
    if info.available:
        print(f"✓ GPU Available")
        print(f"  Backend: {info.backend}")
        if info.device_name:
            print(f"  Device: {info.device_name}")
        if info.memory_total:
            print(f"  Memory: {info.memory_total / 1e9:.2f} GB total")
        if info.compute_capability:
            print(f"  Compute Capability: {info.compute_capability}")
    else:
        print("✗ No GPU available")
        print("  Falling back to CPU computation")
        print("  To enable GPU, install one of:")
        print("    - cupy: pip install cupy-cuda11x")
        print("    - numba: pip install numba")
        print("    - torch: pip install torch")
    
    print("=" * 50 + "\n")


# Thresholds for when GPU becomes beneficial
GPU_THRESHOLDS = {
    "distance_matrix_cities": 30,      # Use GPU for n > 30 cities
    "population_agents": 50,           # Use GPU for population > 50
    "batch_fitness_tours": 100,        # Use GPU for batch > 100 tours
}


def should_use_gpu(operation: str, size: int) -> bool:
    """
    Determine if GPU should be used for an operation based on size.
    
    Args:
        operation: Type of operation ("distance_matrix", "population", "batch_fitness")
        size: Problem size (cities, agents, or batch size)
        
    Returns:
        True if GPU should be used, False otherwise
    """
    if not is_gpu_available():
        return False
    
    threshold_key = f"{operation}_{'cities' if operation == 'distance_matrix' else 'agents' if operation == 'population' else 'tours'}"
    threshold = GPU_THRESHOLDS.get(threshold_key, 50)
    
    return size >= threshold


class ComputeDevice:
    """
    Context manager for automatic CPU/GPU computation selection.
    
    Usage:
        with ComputeDevice(n_cities=100) as device:
            if device.use_gpu:
                # GPU computation
            else:
                # CPU computation
    """
    
    def __init__(self, n_cities: int = 0, n_agents: int = 0, force_gpu: bool = False):
        self.n_cities = n_cities
        self.n_agents = n_agents
        self.force_gpu = force_gpu
        self.use_gpu = False
        
    def __enter__(self):
        if self.force_gpu and is_gpu_available():
            self.use_gpu = True
        elif self.n_cities > 0:
            self.use_gpu = should_use_gpu("distance_matrix", self.n_cities)
        elif self.n_agents > 0:
            self.use_gpu = should_use_gpu("population", self.n_agents)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        pass
