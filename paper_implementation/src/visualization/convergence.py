"""
Convergence plotting for BIOA-TSP.

This module provides functions to visualize the optimization
convergence over iterations.
"""

from typing import List, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_convergence(
    history: List[float],
    save_path: Optional[str] = None,
    title: str = "BIOA Convergence Plot",
    show: bool = True
) -> None:
    """
    Plot the convergence history of the optimization.
    
    Args:
        history: List of best fitness values per iteration
        save_path: Path to save the plot (optional)
        title: Plot title
        show: Whether to display the plot
    """
    plt.figure(figsize=(10, 6))
    
    iterations = range(len(history))
    plt.plot(iterations, history, 'b-', linewidth=2, label='Best Distance')
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Tour Distance (km)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    
    initial = history[0]
    final = history[-1]
    improvement = ((initial - final) / initial) * 100
    
    stats_text = (
        f"Initial: {initial:.2f} km\n"
        f"Final: {final:.2f} km\n"
        f"Improvement: {improvement:.2f}%"
    )
    plt.annotate(
        stats_text,
        xy=(0.98, 0.98),
        xycoords='axes fraction',
        verticalalignment='top',
        horizontalalignment='right',
        fontsize=10,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    )
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Convergence plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_convergence_comparison(
    histories: dict,
    save_path: Optional[str] = None,
    title: str = "Algorithm Comparison",
    show: bool = True
) -> None:
    """
    Plot convergence comparison of multiple algorithms.
    
    Args:
        histories: Dictionary mapping algorithm names to convergence histories
        save_path: Path to save the plot
        title: Plot title
        show: Whether to display
    """
    plt.figure(figsize=(12, 7))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))
    
    for (name, history), color in zip(histories.items(), colors):
        iterations = range(len(history))
        plt.plot(iterations, history, linewidth=2, label=name, color=color)
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Tour Distance (km)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_diversity(
    diversity_history: List[float],
    save_path: Optional[str] = None,
    title: str = "Population Diversity Over Iterations",
    show: bool = True
) -> None:
    """
    Plot population diversity over iterations.
    
    Args:
        diversity_history: List of diversity values per iteration
        save_path: Path to save the plot
        title: Plot title
        show: Whether to display
    """
    plt.figure(figsize=(10, 6))
    
    iterations = range(len(diversity_history))
    plt.plot(iterations, diversity_history, 'g-', linewidth=2)
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Population Diversity', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_convergence_with_diversity(
    convergence_history: List[float],
    diversity_history: List[float],
    save_path: Optional[str] = None,
    title: str = "BIOA Convergence and Diversity",
    show: bool = True
) -> None:
    """
    Plot both convergence and diversity on the same figure.
    
    Args:
        convergence_history: Best distance per iteration
        diversity_history: Population diversity per iteration
        save_path: Path to save
        title: Plot title
        show: Whether to display
    """
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    iterations = range(len(convergence_history))
    
    color1 = 'tab:blue'
    ax1.set_xlabel('Iteration', fontsize=12)
    ax1.set_ylabel('Tour Distance (km)', color=color1, fontsize=12)
    line1 = ax1.plot(iterations, convergence_history, color=color1, 
                     linewidth=2, label='Best Distance')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, alpha=0.3)
    
    ax2 = ax1.twinx()
    color2 = 'tab:green'
    ax2.set_ylabel('Population Diversity', color=color2, fontsize=12)
    line2 = ax2.plot(iterations, diversity_history, color=color2, 
                     linewidth=2, linestyle='--', label='Diversity')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim(0, 1)
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right')
    
    plt.title(title, fontsize=14, fontweight='bold')
    fig.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()
