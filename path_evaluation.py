"""
Path evaluation module for evaluating and visualizing optimized paths
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
from internel.Astar_opt.pathfinder import AStar
from internel.Astar_opt.models import Node
from internel.Astar_opt.radiation_map import RadiationMap
from internel.Astar_opt.config import TIME_SLOTS, PATH_LENGTH_FACTOR, RADIATION_FACTOR

class PathEvaluator:
    def __init__(self, pathfinder):
        """
        Initialize path evaluator
        
        Args:
            pathfinder: PathFinder instance for generating and evaluating paths
        """
        self.pathfinder = pathfinder
        self.radiation_map = pathfinder.radiation_map
        self.path_cache = {}  # Cache path evaluation results

    def _get_path_key(self, path, end_id, hour):
        """Generate unique key for path"""
        # Convert path to tuple of grid IDs, which can be used as dictionary key
        path_ids = tuple(node.grid_id for node in path)
        return (path_ids, end_id, hour)

    def evaluate_path(self, optimized_path, shortest_path, end_id, hour):
        """Evaluate path"""
        # Generate path keys
        optimized_path_key = self._get_path_key(optimized_path, end_id, hour)
        shortest_path_key = self._get_path_key(shortest_path, end_id, hour)
        
        # Check cache
        if shortest_path_key not in self.path_cache:
            # Calculate shortest path metrics
            shortest_length = len(shortest_path)
            shortest_radiation = sum(node.radiation for node in shortest_path)
            self.path_cache[shortest_path_key] = {
                'length': shortest_length,
                'radiation': shortest_radiation
            }
            
        if optimized_path_key not in self.path_cache:
            # Calculate optimized path metrics
            optimized_length = len(optimized_path)
            optimized_radiation = sum(node.radiation for node in optimized_path)
            self.path_cache[optimized_path_key] = {
                'length': optimized_length,
                'radiation': optimized_radiation
            }
            
        # Get cached values
        shortest_metrics = self.path_cache[shortest_path_key]
        optimized_metrics = self.path_cache[optimized_path_key]
        
        # Calculate relative metrics
        length_ratio = optimized_metrics['length'] / shortest_metrics['length']
        radiation_ratio = optimized_metrics['radiation'] / shortest_metrics['radiation']
        
        # Calculate composite score (weights can be adjusted)
        composite_score = radiation_ratio / length_ratio
        
        return {
            'length': optimized_metrics['length'],
            'radiation': optimized_metrics['radiation'],
            'length_ratio': length_ratio,
            'radiation_ratio': radiation_ratio,
            'composite_score': composite_score
        }

    def get_top_paths(self, start_id, end_id, hour, top_n=5):
        """Get top N optimal paths for specified time period"""
        paths = []
        # Generate multiple candidate paths
        for _ in range(20):  # Try 20 times to get enough candidate paths
            path = self.pathfinder.fp(start_id, end_id, hour)
            if path:
                eval_result = self.evaluate_path(path, start_id, end_id, hour)
                if eval_result and eval_result['is_good_path']:
                    paths.append(eval_result)

        # Sort by radiation in descending order, choose paths with highest radiation among those meeting length criteria
        paths.sort(key=lambda x: x['radiation'], reverse=True)
        return paths[:top_n]

    def visualize_paths(self, paths, hour):
        """Visualize comparison of multiple paths"""
        if not paths:
            print("No paths found meeting criteria")
            return

        print(f"\nPath analysis for time period {hour}:00:")
        print("-" * 80)
        print(f"{'Path Length':>12} {'Radiation':>12} {'Length Ratio':>12} {'Radiation Ratio':>12}")
        print("-" * 80)

        for i, path_data in enumerate(paths, 1):
            print(f"Path {i}:")
            print(f"{path_data['length']:>12} {path_data['radiation']:>12.2f} "
                  f"{path_data['length_ratio']:>12.2f} {path_data['radiation_ratio']:>12.2f}")

        print("-" * 80)
        print(f"Shortest path: {paths[0]['shortest_length']}, Radiation: {paths[0]['shortest_radiation']:.2f}")

    def evaluate_paths(self, hour: int, paths_data: pd.DataFrame) -> pd.DataFrame:
        """
        Evaluate all paths for specified time period
        
        Args:
            hour: Time period
            paths_data: DataFrame containing start-end point pairs
            
        Returns:
            pd.DataFrame: Evaluation results
        """
        results = []
        total_paths = len(paths_data)
        print(f"\nEvaluating paths for time period {hour}:00...")
        print(f"Total paths: {total_paths}")
        
        for idx, row in paths_data.iterrows():
            if idx % 1000 == 0:
                print(f"Progress: {idx}/{total_paths}")
                
            start_id, end_id = int(row['s_id']), int(row['e_id'])
            
            # Get shortest path
            shortest_path = self.pathfinder._find_shortest_path(start_id, end_id, hour)
            if not shortest_path:
                continue
                
            shortest_length = len(shortest_path) - 1
            shortest_radiation = sum(node.radiation for node in shortest_path)
            
            # Get optimized path
            optimized_path = self.pathfinder.fp(start_id, end_id, hour)
            if not optimized_path:
                continue
                
            # Calculate optimized path metrics
            opt_length = len(optimized_path) - 1
            opt_radiation = sum(node.radiation for node in optimized_path)
            
            # Check if criteria are met
            length_ratio = opt_length / shortest_length
            radiation_ratio = opt_radiation / shortest_radiation
            
            is_good_path = (length_ratio <= PATH_LENGTH_FACTOR and radiation_ratio >= RADIATION_FACTOR)
            
            result = {
                'start_id': start_id,
                'end_id': end_id,
                'shortest_length': shortest_length,
                'shortest_radiation': shortest_radiation,
                'opt_length': opt_length,
                'opt_radiation': opt_radiation,
                'length_ratio': length_ratio,
                'radiation_ratio': radiation_ratio,
                'is_good_path': is_good_path,
                'shortest_path': [n.grid_id for n in shortest_path],
                'optimized_path': [n.grid_id for n in optimized_path]
            }
            results.append(result)
        
        results_df = pd.DataFrame(results)
        return results_df
    
    def visualize_best_paths(self, hour: int, num_paths: int = 5):
        """
        Visualize best paths for specified time period
        
        Args:
            hour: Time period
            num_paths: Number of paths to display
        """
        paths_data = pd.DataFrame({
            's_id': [1, 2, 3],
            'e_id': [4, 5, 6]
        })
        results_df = self.evaluate_paths(hour, paths_data)
        good_paths = results_df[results_df['is_good_path']].copy()
        
        if len(good_paths) == 0:
            print(f"No paths meeting criteria for time period {hour}")
            return
            
        # Sort by radiation ratio in descending order, choose top num_paths paths
        good_paths = good_paths.sort_values('radiation_ratio', ascending=False).head(num_paths)
        
        # Create grid heatmap
        plt.figure(figsize=(15, 15))
        grid_size = 30
        radiation_grid = np.zeros((grid_size, grid_size))
        
        # Fill radiation values
        for i in range(grid_size):
            for j in range(grid_size):
                grid_id = i * grid_size + j + 1
                node = self.radiation_map.get_node(grid_id, hour)
                radiation_grid[i, j] = node.radiation
        
        plt.imshow(radiation_grid, cmap='YlOrRd')
        plt.colorbar(label='Radiation Value')
        
        # Plot paths
        colors = plt.cm.tab10(np.linspace(0, 1, num_paths))
        for idx, (_, path_data) in enumerate(good_paths.iterrows()):
            # Plot shortest path (dashed line)
            shortest_path = path_data['shortest_path']
            path_coords = [(((n-1)//grid_size), ((n-1)%grid_size)) for n in shortest_path]
            xs, ys = zip(*path_coords)
            plt.plot(ys, xs, '--', color=colors[idx], alpha=0.5, label=f'Shortest Path {idx+1}')
            
            # Plot optimized path (solid line)
            opt_path = path_data['optimized_path']
            path_coords = [(((n-1)//grid_size), ((n-1)%grid_size)) for n in opt_path]
            xs, ys = zip(*path_coords)
            plt.plot(ys, xs, '-', color=colors[idx], 
                    label=f'Optimized Path {idx+1}\n(L:{path_data["length_ratio"]:.2f}, R:{path_data["radiation_ratio"]:.2f})')
        
        plt.title(f'Best Paths at {hour}:00\nRadiation Map and Path Comparison')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(f'best_paths_hour_{hour}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Print path statistics
        print(f"\nBest path statistics for time period {hour}:00:")
        print(f"Total paths meeting criteria: {len(results_df[results_df['is_good_path']])}")
        print("\nDisplayed path details:")
        for idx, path_data in good_paths.iterrows():
            print(f"\nPath {idx+1}:")
            print(f"  Start: {path_data['start_id']}, End: {path_data['end_id']}")
            print(f"  Length ratio: {path_data['length_ratio']:.2f} (optimized/shortest)")
            print(f"  Radiation ratio: {path_data['radiation_ratio']:.2f} (optimized/shortest)")
            print(f"  Optimized path length: {path_data['opt_length']}")
            print(f"  Optimized path radiation: {path_data['opt_radiation']:.2f}")
