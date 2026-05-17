# main.py

from internel.Astar_opt.radiation_map import RadiationMap
from internel.Astar_opt.pathfinder import PathFinder
from internel.Astar_opt.path_evaluation import PathEvaluator
from internel.Astar_opt.config import (
    RADIATION_DATA_FILE, TIME_SLOTS, GRID_SIZE,
    BATCH_SIZE, PATH_LENGTH_FACTOR, RADIATION_FACTOR,
    TOTAL_GRIDS, CURRENT_HOUR, MAX_RAD_HOUR, MIN_RAD_HOUR,
    RESULTS_DIR
)
from internel.Astar_opt.visualization import visualize_paths, visualize_radiation_trend
import pandas as pd
from tqdm import tqdm
import argparse
import os
import json


class PathOptimizationSystem:
    def __init__(self, radiation_data_file: str):
        self.radiation_map = RadiationMap(radiation_data_file)
        self.pathfinder = PathFinder(self.radiation_map)
        self.evaluator = PathEvaluator(self.pathfinder)

    def find_path(self, start_coords: tuple, end_coords: tuple, hour: int, preference: str):
        """Find path from start to end coordinates."""
        ax, ay = start_coords
        bx, by = end_coords
        start_id = ax * GRID_SIZE + ay + 1  # Convert (ax, ay) to grid ID
        end_id = bx * GRID_SIZE + by + 1  # Convert (bx, by) to grid ID

        all_paths = self.evaluate_paths(start_id, end_id, hour, preference)

        # Save results and return file path
        if all_paths:
            path_coordinates = [(node.grid_id, self.get_coordinates(node.grid_id)) for node in all_paths[0]['path']]
            json_results = self.save_results(all_paths, hour, path_coordinates)
            return os.path.join(RESULTS_DIR, f'path_results_{hour:02d}.csv'), all_paths[
                0], path_coordinates, json_results
        else:
            return None, None, None, None

    def get_coordinates(self, grid_id: int) -> tuple:
        """Convert grid ID to (x, y) coordinates."""
        x = (grid_id - 1) % GRID_SIZE
        y = (grid_id - 1) // GRID_SIZE
        return (x, y)

    def evaluate_paths(self, start_id: int, end_id: int, hour: int, preference: str):
        """Evaluate paths for a specific start and end point."""
        shortest_path = self.pathfinder._find_shortest_path(start_id, end_id, hour)
        optimized_paths = self.pathfinder.find_path(start_id, end_id, hour)

        all_paths = []
        if shortest_path and optimized_paths:
            optimized_path = self.pathfinder.select_solution(optimized_paths, preference=preference)
            if optimized_path:
                evaluation = self.evaluator.evaluate_path(optimized_path, shortest_path, end_id, hour)
                all_paths.append({
                    'start_id': start_id,
                    'end_id': end_id,
                    'shortest_path': shortest_path,
                    'path': optimized_path,
                    'length': evaluation['length'],
                    'radiation': evaluation['radiation'],
                    'score': evaluation['composite_score'],
                })

        return all_paths

    def visualize_results(self, best_paths, hour):
        """Visualize the best paths found."""
        for path_info in best_paths:
            visualize_paths(self.radiation_map,
                            path_info['shortest_path'],
                            path_info['path'],
                            hour=hour,
                            start_id=path_info['start_id'],
                            end_id=path_info['end_id'])

    def save_results(self, paths, hour, path_coordinates):
        """Save evaluation results for all paths and return JSON."""
        output_file = os.path.join(RESULTS_DIR, f'path_results_{hour:02d}.csv')
        results = []

        for path in paths:
            result = {
                'start_id': path['start_id'],
                'end_id': path['end_id'],
                'shortest_length': len(path['shortest_path']),
                'optimized_length': len(path['path']),
                'shortest_radiation': sum(node.radiation for node in path['shortest_path']),
                'optimized_radiation': sum(node.radiation for node in path['path']),
                'score': path['score'],
                'path_coordinates': path_coordinates  # Add path coordinates
            }
            results.append(result)

        # Save results to CSV
        df = pd.DataFrame(results)
        df.to_csv(output_file, index=False)
        print(f"Results saved to: {output_file}")

        # Return results as JSON
        return json.dumps(results, indent=4)  # Return JSON formatted string


# @name: run
# @params: ax, ay, bx, by: a(x,y) -> b(x,y)
# @params: hour: hour of the day
# @params: preference: 'max_radiation', 'shortest' or 'optimized'
# @returns: a json data
def run(ax: int, ay: int, bx: int, by: int, hour: int, preference: str):
    """Main function to run the path optimization system."""
    system = PathOptimizationSystem(RADIATION_DATA_FILE)
    file_path, best_path, path_coordinates, json_results = system.find_path((ax, ay), (bx, by), hour, preference)

    # Output the specific path details
    if best_path:
        print(f"\n=== Best Path Found ({hour}:00) ===")
        print(f"Start: {best_path['start_id']}, End: {best_path['end_id']}")
        print(f"Path Length: {best_path['length']}")
        print(f"Total Radiation: {best_path['radiation']:.2f}")
        print(f"Score: {best_path['score']:.2f}")
        print("Optimized Path Nodes:")
        for node in best_path['path']:
            print(f"Node ID: {node.grid_id}, Radiation: {node.radiation:.2f}")

        # Output path coordinates
        print("Path Coordinates (x, y):")
        for grid_id, coords in path_coordinates:
            print(f"Grid ID: {grid_id}, Coordinates: {coords}")

    return json_results


if __name__ == "__main__":
    # Example parameters for testing
    ax, ay = 1, 2  # Start coordinates
    bx, by = 23, 24  # End coordinates
    test_hour = 12  # Specify the hour for evaluation
    test_preference = 'max_radiation'  # Specify the path preference
    result_json = run(ax, ay, bx, by, test_hour, test_preference)
    print(f"Results in JSON format: {result_json}")
    print(type(result_json))
