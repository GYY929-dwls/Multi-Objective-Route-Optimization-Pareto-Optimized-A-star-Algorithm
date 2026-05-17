"""
Data models for path optimization
"""

class Node:
    def __init__(self, grid_id: int, radiation: float):
        """
        Initialize a grid node
        
        Args:
            grid_id: Grid ID
            radiation: Radiation value at this node
        """
        self.grid_id = grid_id
        self.radiation = radiation
        self.g_cost = float('inf')
        self.radiation_sum = 0
        self.h_cost = 0
        self.parent = None
        self.movement_cost = 1.0

    def __lt__(self, other):
        """Compare nodes based on f_cost for A* search"""
        if not isinstance(other, Node):
            return False
        return (self.g_cost + self.h_cost) < (other.g_cost + other.h_cost)

    def __eq__(self, other):
        """Check if two nodes are equal based on grid_id"""
        if not isinstance(other, Node):
            return False
        return self.grid_id == other.grid_id
        
    def __hash__(self):
        """Hash function for node"""
        return hash(self.grid_id)

    def reset(self):
        """Reset node's pathfinding state"""
        self.g_cost = float('inf')
        self.radiation_sum = 0
        self.h_cost = 0
        self.parent = None
        self.movement_cost = 1.0
