"""
City data loading utilities for BIOA-TSP.

This module handles loading city data from CSV files and
provides utilities for selecting subsets of cities.
"""

from dataclasses import dataclass
from typing import List, Optional, Dict
from pathlib import Path
import pandas as pd
import unicodedata


@dataclass
class City:
    """
    Represents a city with geographic coordinates.
    
    Attributes:
        name: City name
        latitude: Latitude coordinate (degrees)
        longitude: Longitude coordinate (degrees)
        state: State/region name (optional)
        population: City population (optional)
    """
    name: str
    latitude: float
    longitude: float
    state: Optional[str] = None
    population: Optional[int] = None
    
    def __repr__(self) -> str:
        return f"City({self.name}, lat={self.latitude:.4f}, lon={self.longitude:.4f})"
    
    @property
    def coordinates(self) -> tuple:
        """Return (latitude, longitude) tuple for geopy compatibility."""
        return (self.latitude, self.longitude)


def normalize_city_name(name: str) -> str:
    """
    Normalize city name for matching (remove diacritics, lowercase).
    
    Args:
        name: Original city name
        
    Returns:
        Normalized city name for comparison
    """
    normalized = unicodedata.normalize('NFD', name)
    ascii_name = normalized.encode('ascii', 'ignore').decode('ascii')
    return ascii_name.lower().strip()


def load_cities(csv_path: str) -> List[City]:
    """
    Load all cities from a CSV file.
    
    Expected CSV columns: city, lat, lng, admin_name (state), population
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        List of City objects
        
    Raises:
        FileNotFoundError: If CSV file doesn't exist
        ValueError: If required columns are missing
    """
    path = Path(csv_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Cities file not found: {csv_path}")
    
    df = pd.read_csv(path)
    
    required_cols = ['city', 'lat', 'lng']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    cities = []
    for _, row in df.iterrows():
        city = City(
            name=row['city'],
            latitude=float(row['lat']),
            longitude=float(row['lng']),
            state=row.get('admin_name'),
            population=int(row['population']) if pd.notna(row.get('population')) else None
        )
        cities.append(city)
    
    return cities


def create_city_lookup(cities: List[City]) -> Dict[str, City]:
    """
    Create a lookup dictionary for cities by normalized name.
    
    Args:
        cities: List of City objects
        
    Returns:
        Dictionary mapping normalized names to City objects
    """
    lookup = {}
    for city in cities:
        normalized = normalize_city_name(city.name)
        lookup[normalized] = city
        lookup[city.name] = city
    return lookup


def select_cities(
    all_cities: List[City], 
    selected_names: List[str],
    strict: bool = False
) -> List[City]:
    """
    Select a subset of cities by name.
    
    Performs fuzzy matching using normalized names to handle
    diacritics and case differences.
    
    Args:
        all_cities: List of all available cities
        selected_names: List of city names to select
        strict: If True, raise error for unmatched cities
        
    Returns:
        List of selected City objects
        
    Raises:
        ValueError: If strict=True and some cities not found
    """
    lookup = create_city_lookup(all_cities)
    selected = []
    not_found = []
    
    for name in selected_names:
        normalized = normalize_city_name(name)
        
        if name in lookup:
            selected.append(lookup[name])
        elif normalized in lookup:
            selected.append(lookup[normalized])
        else:
            for city_name, city in lookup.items():
                if normalized in normalize_city_name(city_name):
                    selected.append(city)
                    break
            else:
                not_found.append(name)
    
    if not_found:
        msg = f"Cities not found in dataset: {not_found}"
        if strict:
            raise ValueError(msg)
        else:
            print(f"Warning: {msg}")
            print("Available cities (first 20):", [c.name for c in all_cities[:20]])
    
    return selected


def get_city_names(cities: List[City]) -> List[str]:
    """Get list of city names from City objects."""
    return [city.name for city in cities]


def print_cities_info(cities: List[City]) -> None:
    """Print information about selected cities."""
    print(f"\n{'='*60}")
    print(f"Selected Cities ({len(cities)} total)")
    print(f"{'='*60}")
    print(f"{'City':<20} {'State':<20} {'Lat':>10} {'Lon':>10}")
    print(f"{'-'*60}")
    for city in cities:
        state = city.state or "N/A"
        print(f"{city.name:<20} {state:<20} {city.latitude:>10.4f} {city.longitude:>10.4f}")
    print(f"{'='*60}\n")
