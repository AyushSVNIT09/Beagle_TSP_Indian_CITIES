"""
Configuration settings for BIOA-TSP.

This module handles loading and validating configuration parameters
from YAML files and provides dataclasses for type-safe access.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path
import yaml


@dataclass
class AlgorithmConfig:
    """Configuration for BIOA algorithm parameters."""
    num_agents: int = 20
    max_iterations: int = 200
    swap_probability: float = 0.2
    random_seed: Optional[int] = 42
    
    def __post_init__(self):
        """Validate algorithm parameters."""
        if self.num_agents < 2:
            raise ValueError("num_agents must be at least 2")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if not 0.0 <= self.swap_probability <= 1.0:
            raise ValueError("swap_probability must be between 0.0 and 1.0")


@dataclass
class DataConfig:
    """Configuration for data loading."""
    cities_file: str = "data/indian_cities.csv"
    selected_cities: List[str] = field(default_factory=lambda: [
        "Mumbai", "Pune", "Nāgpur", "Nāsik", "Aurangābād",
        "Āgra", "Jaipur", "Indore", "Hyderābād"
    ])


@dataclass
class OutputConfig:
    """Configuration for output settings."""
    save_convergence_plot: bool = True
    save_route_map: bool = True
    save_results_json: bool = True
    output_directory: str = "outputs"
    convergence_plot_name: str = "convergence.png"
    route_map_name: str = "optimized_route.html"
    results_file_name: str = "results.json"


@dataclass
class VisualizationConfig:
    """Configuration for visualization settings."""
    map_zoom_start: int = 5
    map_center_lat: float = 22.0
    map_center_lon: float = 78.0
    route_color: str = "blue"
    route_weight: int = 3
    marker_color: str = "red"
    start_marker_color: str = "green"


@dataclass
class BIOAConfig:
    """
    Main configuration class for BIOA-TSP.
    
    Aggregates all configuration sections into a single object.
    """
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    data: DataConfig = field(default_factory=DataConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "BIOAConfig":
        """Create BIOAConfig from a dictionary."""
        algorithm = AlgorithmConfig(**config_dict.get("algorithm", {}))
        data = DataConfig(**config_dict.get("data", {}))
        output = OutputConfig(**config_dict.get("output", {}))
        visualization = VisualizationConfig(**config_dict.get("visualization", {}))
        
        return cls(
            algorithm=algorithm,
            data=data,
            output=output,
            visualization=visualization
        )


def load_config(config_path: str = "config.yaml") -> BIOAConfig:
    """
    Load configuration from a YAML file.
    
    Args:
        config_path: Path to the YAML configuration file.
        
    Returns:
        BIOAConfig object with loaded settings.
        
    Raises:
        FileNotFoundError: If config file doesn't exist.
        yaml.YAMLError: If config file is invalid YAML.
    """
    path = Path(config_path)
    
    if not path.exists():
        print(f"Config file not found at {config_path}, using defaults.")
        return BIOAConfig()
    
    with open(path, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)
    
    if config_dict is None:
        return BIOAConfig()
    
    return BIOAConfig.from_dict(config_dict)


def save_config(config: BIOAConfig, config_path: str = "config.yaml") -> None:
    """
    Save configuration to a YAML file.
    
    Args:
        config: BIOAConfig object to save.
        config_path: Path to save the YAML file.
    """
    config_dict = {
        "algorithm": {
            "num_agents": config.algorithm.num_agents,
            "max_iterations": config.algorithm.max_iterations,
            "swap_probability": config.algorithm.swap_probability,
            "random_seed": config.algorithm.random_seed,
        },
        "data": {
            "cities_file": config.data.cities_file,
            "selected_cities": config.data.selected_cities,
        },
        "output": {
            "save_convergence_plot": config.output.save_convergence_plot,
            "save_route_map": config.output.save_route_map,
            "save_results_json": config.output.save_results_json,
            "output_directory": config.output.output_directory,
            "convergence_plot_name": config.output.convergence_plot_name,
            "route_map_name": config.output.route_map_name,
            "results_file_name": config.output.results_file_name,
        },
        "visualization": {
            "map_zoom_start": config.visualization.map_zoom_start,
            "map_center_lat": config.visualization.map_center_lat,
            "map_center_lon": config.visualization.map_center_lon,
            "route_color": config.visualization.route_color,
            "route_weight": config.visualization.route_weight,
            "marker_color": config.visualization.marker_color,
            "start_marker_color": config.visualization.start_marker_color,
        },
    }
    
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
