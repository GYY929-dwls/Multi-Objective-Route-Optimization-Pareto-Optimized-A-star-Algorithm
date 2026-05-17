"""
Radiation map module, responsible for handling radiation data and grid management
"""
import os
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from internel.Astar_opt.models import Node
from internel.Astar_opt.config import GRID_SIZE, TOTAL_GRIDS, TIME_SLOTS, RADIATION_COLUMNS

class RadiationMap:
    def __init__(self, csv_file: str):
        """
        Initialize radiation map
        
        Args:
            csv_file: Path to CSV data file
        """
        self.csv_file = csv_file
        self.data: Optional[pd.DataFrame] = None
        self.grids: Dict[int, Dict[int, Node]] = {}  
        self.radiation_cache = {} 
        self.load_data()

    def load_data(self):
        """Load CSV data and initialize grid"""
        self.data = pd.read_csv(self.csv_file)
        print("\nLoading data file...")
        print(f"Total paths: {len(self.data)}")
        
        for hour in TIME_SLOTS:
            self.grids[hour] = {}
            radiation_col = f'radiation_{hour}'
            
            radiation_array = self.data[radiation_col].values
            self.radiation_cache[hour] = radiation_array
            
            for i in range(1, TOTAL_GRIDS + 1):
                radiation_value = radiation_array[i-1]
                self.grids[hour][i] = Node(i, radiation_value)
        
        print(f"Successfully created grid nodes: {TOTAL_GRIDS} for each time slot")

    def get_neighbors(self, node: Node, hour: int) -> List[Node]:
        """
        Get neighboring nodes for a given node at specified hour
        Including diagonal movements with √2 distance
        
        Args:
            node: Current node
            hour: Time slot
            
        Returns:
            List[Node]: List of neighboring nodes with their movement costs
        """
        neighbors = []
        
        # Calculate current row and column (0-based)
        current_row = (node.grid_id - 1) // GRID_SIZE
        current_col = (node.grid_id - 1) % GRID_SIZE
        
        # Eight directions: Up, Up-Right, Right, Down-Right, Down, Down-Left, Left, Up-Left
        directions = [
            (-1, 0, 1.0),    # Up (cost: 1.0)
            (-1, 1, 1.414),  # Up-Right (cost: √2)
            (0, 1, 1.0),     # Right (cost: 1.0)
            (1, 1, 1.414),   # Down-Right (cost: √2)
            (1, 0, 1.0),     # Down (cost: 1.0)
            (1, -1, 1.414),  # Down-Left (cost: √2)
            (0, -1, 1.0),    # Left (cost: 1.0)
            (-1, -1, 1.414)  # Up-Left (cost: √2)
        ]
        
        for dx, dy, cost in directions:
            new_row = current_row + dx
            new_col = current_col + dy
            
            if 0 <= new_row < GRID_SIZE and 0 <= new_col < GRID_SIZE:
                new_grid_id = new_row * GRID_SIZE + new_col + 1
                neighbor = self.grids[hour].get(new_grid_id)
                if neighbor:
                    # Set movement cost for this neighbor
                    neighbor.movement_cost = cost
                    neighbors.append(neighbor)
        
        return neighbors

    def get_max_radiation(self, hour: int) -> float:
        """
        Get maximum radiation value for specified hour
        
        Args:
            hour: Time slot
            
        Returns:
            float: Maximum radiation value
        """
        return max(node.radiation for node in self.grids[hour].values())

    def get_unique_paths(self) -> pd.DataFrame:
        """
        Get all unique start-end point pairs
        
        Returns:
            pd.DataFrame: DataFrame containing unique start-end pairs
        """
        return self.data[['s_id', 'e_id']].drop_duplicates()

    def get_node(self, grid_id: int, hour: int) -> Node:
        """
        Get grid node for specified hour
        
        Args:
            grid_id: Grid ID
            hour: Time slot
            
        Returns:
            Node: Grid node
        """
        return self.grids[hour][grid_id]

    def reset_nodes(self, hour: int):
        """
        Reset search state of all nodes for specified hour
        
        Args:
            hour: Time slot
        """
        for node in self.grids[hour].values():
            node.reset()

    def get_path_radiation(self, path: List[Node], hour: int) -> float:
        """
        Calculate total radiation for specified path at given hour
        Using numpy vectorized operations for better performance
        """
        # Get IDs of all nodes in path
        node_ids = np.array([node.grid_id for node in path]) - 1  # Convert to 0-based index
        
        # Use cached radiation values array
        radiation_values = self.radiation_cache[hour][node_ids]
        
        # Calculate total radiation
        return float(np.sum(radiation_values))
