"""
Route map visualization for BIOA-TSP.

This module provides functions to create interactive maps
showing TSP routes using Folium.
"""

from typing import List, Optional
from pathlib import Path
import folium
from folium import plugins

import sys
sys.path.append(str(Path(__file__).parent.parent))
from data.loader import City


def create_route_map(
    cities: List[City],
    tour: List[int],
    save_path: Optional[str] = None,
    title: str = "BIOA Optimized TSP Route",
    route_color: str = "blue",
    route_weight: int = 3,
    marker_color: str = "red",
    start_marker_color: str = "green",
    zoom_start: int = 5
) -> folium.Map:
    """
    Create an interactive map showing the optimized TSP route.
    
    Args:
        cities: List of City objects
        tour: List of city indices representing the tour order
        save_path: Path to save the HTML map
        title: Map title
        route_color: Color of the route line
        route_weight: Thickness of the route line
        marker_color: Color of city markers
        start_marker_color: Color of starting city marker
        zoom_start: Initial zoom level
        
    Returns:
        Folium Map object
    """
    lats = [cities[i].latitude for i in tour]
    lons = [cities[i].longitude for i in tour]
    center_lat = sum(lats) / len(lats)
    center_lon = sum(lons) / len(lons)
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles='OpenStreetMap'
    )
    
    folium.TileLayer('cartodbpositron', name='Light Map').add_to(m)
    folium.TileLayer('cartodbdark_matter', name='Dark Map').add_to(m)
    
    route_coords = []
    for idx in tour:
        city = cities[idx]
        route_coords.append([city.latitude, city.longitude])
    route_coords.append([cities[tour[0]].latitude, cities[tour[0]].longitude])
    
    folium.PolyLine(
        route_coords,
        color=route_color,
        weight=route_weight,
        opacity=0.8,
        popup=title
    ).add_to(m)
    
    for i, idx in enumerate(tour):
        city = cities[idx]
        
        if i == 0:
            color = start_marker_color
            icon = folium.Icon(color=color, icon='play', prefix='fa')
            popup_text = f"<b>START: {city.name}</b><br>Order: 1"
        else:
            color = marker_color
            icon = folium.Icon(color=color, icon='info-sign')
            popup_text = f"<b>{city.name}</b><br>Order: {i + 1}"
        
        if city.state:
            popup_text += f"<br>State: {city.state}"
        popup_text += f"<br>Lat: {city.latitude:.4f}<br>Lon: {city.longitude:.4f}"
        
        folium.Marker(
            location=[city.latitude, city.longitude],
            popup=folium.Popup(popup_text, max_width=200),
            tooltip=f"{i+1}. {city.name}",
            icon=icon
        ).add_to(m)
    
    folium.LayerControl().add_to(m)
    
    plugins.Fullscreen().add_to(m)
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        m.save(save_path)
        print(f"Route map saved to: {save_path}")
    
    return m


def create_comparison_map(
    cities: List[City],
    initial_tour: List[int],
    optimized_tour: List[int],
    save_path: Optional[str] = None,
    zoom_start: int = 5
) -> folium.Map:
    """
    Create a map comparing initial and optimized routes.
    
    Args:
        cities: List of City objects
        initial_tour: Initial tour order
        optimized_tour: Optimized tour order
        save_path: Path to save HTML
        zoom_start: Initial zoom level
        
    Returns:
        Folium Map object
    """
    lats = [city.latitude for city in cities]
    lons = [city.longitude for city in cities]
    center_lat = sum(lats) / len(lats)
    center_lon = sum(lons) / len(lons)
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles='cartodbpositron'
    )
    
    initial_group = folium.FeatureGroup(name='Initial Route (Red)')
    optimized_group = folium.FeatureGroup(name='Optimized Route (Green)')
    
    initial_coords = []
    for idx in initial_tour:
        city = cities[idx]
        initial_coords.append([city.latitude, city.longitude])
    initial_coords.append([cities[initial_tour[0]].latitude, 
                          cities[initial_tour[0]].longitude])
    
    folium.PolyLine(
        initial_coords,
        color='red',
        weight=2,
        opacity=0.6,
        dash_array='10'
    ).add_to(initial_group)
    
    optimized_coords = []
    for idx in optimized_tour:
        city = cities[idx]
        optimized_coords.append([city.latitude, city.longitude])
    optimized_coords.append([cities[optimized_tour[0]].latitude,
                            cities[optimized_tour[0]].longitude])
    
    folium.PolyLine(
        optimized_coords,
        color='green',
        weight=3,
        opacity=0.8
    ).add_to(optimized_group)
    
    for city in cities:
        folium.CircleMarker(
            location=[city.latitude, city.longitude],
            radius=6,
            color='blue',
            fill=True,
            popup=city.name
        ).add_to(m)
    
    initial_group.add_to(m)
    optimized_group.add_to(m)
    folium.LayerControl().add_to(m)
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        m.save(save_path)
        print(f"Comparison map saved to: {save_path}")
    
    return m


def create_animated_route(
    cities: List[City],
    tour: List[int],
    save_path: Optional[str] = None,
    zoom_start: int = 5
) -> folium.Map:
    """
    Create a map with animated route visualization.
    
    Args:
        cities: List of City objects
        tour: Tour order
        save_path: Path to save HTML
        zoom_start: Initial zoom level
        
    Returns:
        Folium Map object
    """
    lats = [cities[i].latitude for i in tour]
    lons = [cities[i].longitude for i in tour]
    center_lat = sum(lats) / len(lats)
    center_lon = sum(lons) / len(lons)
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles='cartodbpositron'
    )
    
    route_coords = []
    for idx in tour:
        city = cities[idx]
        route_coords.append([city.latitude, city.longitude])
    route_coords.append([cities[tour[0]].latitude, cities[tour[0]].longitude])
    
    plugins.AntPath(
        locations=route_coords,
        color='blue',
        weight=4,
        opacity=0.8,
        delay=1000
    ).add_to(m)
    
    for i, idx in enumerate(tour):
        city = cities[idx]
        folium.CircleMarker(
            location=[city.latitude, city.longitude],
            radius=8,
            color='red' if i == 0 else 'blue',
            fill=True,
            fillColor='red' if i == 0 else 'blue',
            fillOpacity=0.7,
            popup=f"{i+1}. {city.name}"
        ).add_to(m)
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        m.save(save_path)
        print(f"Animated route map saved to: {save_path}")
    
    return m
