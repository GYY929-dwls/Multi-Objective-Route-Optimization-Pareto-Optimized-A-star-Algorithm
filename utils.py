"""
Utility functions module providing general helper functions
"""
from typing import Tuple
from internel.Astar_opt.models import Node
from internel.Astar_opt.config import GRID_SIZE

def grid_id_to_coordinates(grid_id: int) -> Tuple[int, int]:
    """
    Convert grid ID to row-column coordinates
    
    Args:
        grid_id: Grid ID (1-based)
        
    Returns:
        Tuple[int, int]: (row, column) coordinates (0-based)
    """
    return (grid_id - 1) // GRID_SIZE, (grid_id - 1) % GRID_SIZE

def coordinates_to_grid_id(row: int, col: int) -> int:
    """
    Convert row-column coordinates to grid ID
    
    Args:
        row: Row coordinate (0-based)
        col: Column coordinate (0-based)
        
    Returns:
        int: Grid ID (1-based)
    """
    return row * GRID_SIZE + col + 1

def manhattan_distance(node1: Node, node2: Node) -> float:
    """
    Calculate Manhattan distance between two nodes
    
    Args:
        node1: Start node
        node2: Target node
        
    Returns:
        float: Manhattan distance
    """
    row1, col1 = grid_id_to_coordinates(node1.grid_id)
    row2, col2 = grid_id_to_coordinates(node2.grid_id)
    return abs(row1 - row2) + abs(col1 - col2)

def chebyshev_distance(node1: Node, node2: Node) -> float:
    """
    Calculate Chebyshev distance between two nodes
    More suitable for grids with diagonal movement
    
    Args:
        node1: Start node
        node2: Target node
        
    Returns:
        float: Chebyshev distance (max(|dx|, |dy|))
    """
    row1, col1 = grid_id_to_coordinates(node1.grid_id)
    row2, col2 = grid_id_to_coordinates(node2.grid_id)
    return max(abs(row1 - row2), abs(col1 - col2))

def is_dominated(node1: Node, node2: Node) -> bool:
    """
    Check if node1 is dominated by node2
    
    Args:
        node1: Node to be checked
        node2: Comparison node
        
    Returns:
        bool: Returns True if node1 is dominated by node2
    """
    # Lower g_cost (distance) and higher total radiation (-r_cost) are better
    return (node2.g_cost <= node1.g_cost and 
            node2.r_cost <= node1.r_cost and  # Remember r_cost is negative
            (node2.g_cost < node1.g_cost or node2.r_cost < node1.r_cost))
