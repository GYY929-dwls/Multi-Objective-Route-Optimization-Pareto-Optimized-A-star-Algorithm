"""
Path Planning Module: Implementation of Multi-Objective A* Algorithm

Algorithm Principles:
1. Multi-Objective A* Algorithm Overview:
   - Extends traditional A* algorithm to optimize both path length and radiation exposure
   - Uses Pareto optimization to handle multiple objectives
   - Ensures solution feasibility through constraints

2. Core Components:
   - g_cost: Actual path length from start to current node
   - h_cost: Estimated distance to goal (Chebyshev distance)
   - radiation_sum: Cumulative radiation along the path (maximization objective)

3. Constraints:
   - Path Length Constraint: L ≤ α·L_shortest
     * L: Current path length
     * L_shortest: Shortest path length
     * α: PATH_LENGTH_FACTOR (default 1.2)

4. Algorithm Steps:
   a) First compute shortest path as baseline
   b) Use multi-objective A* to build Pareto front:
      - Initialize start node (g_cost=0, radiation_sum=initial radiation)
      - Use priority queue for open set
      - Update both distance and radiation during expansion
      - Maintain non-dominated solutions
   c) Select solution based on preference:
      - 'shortest': Minimize path length
      - 'max_radiation': Maximize radiation exposure
      - 'balanced': Balance both objectives

5. Pareto Optimization:
   - Dominance: Path A dominates Path B if:
     * A's length ≤ B's length
     * A's radiation ≥ B's radiation
     * At least one strictly better
   - Non-dominated Solutions: Forms Pareto front
   - Solution Selection: Based on preference

6. Implementation Features:
   - Efficient dominance checking
   - Parallel processing for large-scale computation
   - Flexible preference-based solution selection
"""

import heapq
import os
import pandas as pd
from typing import List, Dict, Optional, Tuple, Set
from internel.Astar_opt.models import Node
from internel.Astar_opt.radiation_map import RadiationMap
from internel.Astar_opt.utils import chebyshev_distance, is_dominated
from internel.Astar_opt.config import PATH_LENGTH_FACTOR, OUTPUT_DIR, BATCH_SIZE, TIME_SLOTS, RADIATION_FACTOR

class PathFinder:
    """A* pathfinding algorithm implementing multi-objective optimization"""
    
    def __init__(self, radiation_map: RadiationMap):
        """
        Initialize pathfinder with radiation map
        
        Args:
            radiation_map: RadiationMap object containing grid and radiation data
        """
        self.radiation_map = radiation_map
        # Create output directory if not exists
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)
        self.open_set: Set[Node] = set()
        self.closed_set: Set[Node] = set()

    def find_path(self, start_id: int, end_id: int, hour: int) -> List[List[Node]]:
        """
        Multi-objective A* search
        
        Args:
            start_id: Starting grid ID
            end_id: Target grid ID
            hour: Time slot
            
        Returns:
            List[List[Node]]: List of non-dominated paths (Pareto front)
        """
        # First find shortest path as baseline
        shortest_path = self._find_shortest_path(start_id, end_id, hour)
        if not shortest_path:
            return []
        shortest_length = len(shortest_path)
        max_allowed_length = int(shortest_length * PATH_LENGTH_FACTOR)
        
        # Reset nodes and start multi-objective search
        self.radiation_map.reset_nodes(hour)
        start_node = self.radiation_map.get_node(start_id, hour)
        end_node = self.radiation_map.get_node(end_id, hour)
        
        start_node.g_cost = 0
        start_node.radiation_sum = start_node.radiation
        start_node.h_cost = chebyshev_distance(start_node, end_node)
        
        open_set = []
        heapq.heappush(open_set, start_node)
        closed_set = set()
        pareto_front = [shortest_path]  # Add shortest path to Pareto front
        
        while open_set:
            current = heapq.heappop(open_set)
            
            if current.grid_id == end_id:
                path = self._reconstruct_path(current)
                if len(path) <= max_allowed_length:  # Check length constraint
                    if not any(self._dominates(existing_path, path) for existing_path in pareto_front):
                        pareto_front = [p for p in pareto_front if not self._dominates(path, p)]
                        pareto_front.append(path)
                continue
            
            if current.grid_id in closed_set:
                continue
            
            closed_set.add(current.grid_id)
            
            for neighbor in self.radiation_map.get_neighbors(current, hour):
                if neighbor.grid_id in closed_set:
                    continue
                    
                new_g_cost = current.g_cost + neighbor.movement_cost
                
                # Check length constraint
                if new_g_cost > max_allowed_length:
                    continue
                    
                new_radiation = current.radiation_sum + neighbor.radiation
                
                # Apply path length constraint
                if new_g_cost <= shortest_length * PATH_LENGTH_FACTOR:
                    if (new_g_cost < neighbor.g_cost or new_radiation > neighbor.radiation_sum):
                        neighbor.parent = current
                        neighbor.g_cost = new_g_cost
                        neighbor.radiation_sum = new_radiation
                        neighbor.h_cost = chebyshev_distance(neighbor, end_node)
                        
                        if neighbor not in open_set:
                            heapq.heappush(open_set, neighbor)
                        else:
                            open_set.remove(neighbor)
                            heapq.heappush(open_set, neighbor)
        
        return pareto_front

    def _dominates(self, path1: List[Node], path2: List[Node]) -> bool:
        """
        Check if path1 dominates path2 (Pareto dominance)
        
        Args:
            path1: First path
            path2: Second path
            
        Returns:
            bool: True if path1 dominates path2
        """
        length1 = len(path1)
        length2 = len(path2)
        radiation1 = sum(node.radiation for node in path1)
        radiation2 = sum(node.radiation for node in path2)
        
        return (length1 <= length2 and radiation1 >= radiation2 and
                (length1 < length2 or radiation1 > radiation2))

    def select_solution(self, pareto_front: List[List[Node]], 
                       preference: str = 'balanced') -> List[Node]:
        """
        Select solution from Pareto front based on preference
        
        Args:
            pareto_front: List of non-dominated paths
            preference: Solution preference ('shortest', 'max_radiation', or 'balanced')
            
        Returns:
            List[Node]: Selected path based on preference
        """
        if not pareto_front:
            return None
        
        if preference == 'shortest':
            return min(pareto_front, key=len)
        elif preference == 'max_radiation':
            return max(pareto_front, 
                      key=lambda p: sum(n.radiation for n in p))
        else:  # balanced
            # Select most balanced solution after normalization
            best_score = float('-inf')
            best_path = None
            
            # Calculate normalization parameters
            lengths = [len(p) for p in pareto_front]
            radiations = [sum(n.radiation for n in p) for p in pareto_front]
            min_len, max_len = min(lengths), max(lengths)
            min_rad, max_rad = min(radiations), max(radiations)
            
            for path in pareto_front:
                length = len(path)
                radiation = sum(n.radiation for n in path)
                
                # Normalize values
                if max_len != min_len:
                    norm_length = (length - min_len) / (max_len - min_len)
                else:
                    norm_length = 0
                    
                if max_rad != min_rad:
                    norm_radiation = (radiation - min_rad) / (max_rad - min_rad)
                else:
                    norm_radiation = 0
                
                # Balance score (minimize length, maximize radiation)
                score = norm_radiation - norm_length
                
                if score > best_score:
                    best_score = score
                    best_path = path
            
            return best_path

    class ShortestPathNode:
        """Wrapper class for Node to be used in shortest path finding"""
        def __init__(self, node):
            self.node = node
            
        def __lt__(self, other):
            """Compare nodes based on f_cost for shortest path search"""
            return (self.node.g_cost + self.node.h_cost) < (other.node.g_cost + other.node.h_cost)

    def _find_shortest_path(self, start_id: int, end_id: int, hour: int) -> List[Node]:
        """
        Find shortest path using A* (distance only)
        
        Args:
            start_id: Starting grid ID
            end_id: Target grid ID
            hour: Time slot
            
        Returns:
            List[Node]: Shortest path nodes
        """
        self.radiation_map.reset_nodes(hour)
        start_node = self.radiation_map.get_node(start_id, hour)
        end_node = self.radiation_map.get_node(end_id, hour)
        
        # Initialize start node
        start_node.g_cost = 0
        start_node.h_cost = chebyshev_distance(start_node, end_node)
        
        open_set = []
        heapq.heappush(open_set, self.ShortestPathNode(start_node))
        closed_set = set()
        
        while open_set:
            current = heapq.heappop(open_set).node
            
            if current.grid_id == end_id:
                return self._reconstruct_path(current)
            
            closed_set.add(current.grid_id)
            
            for neighbor in self.radiation_map.get_neighbors(current, hour):
                if neighbor.grid_id in closed_set:
                    continue
                    
                new_g_cost = current.g_cost + neighbor.movement_cost
                
                if new_g_cost < neighbor.g_cost:
                    neighbor.parent = current
                    neighbor.g_cost = new_g_cost
                    neighbor.h_cost = chebyshev_distance(neighbor, end_node)
                    
                    if all(n.node.grid_id != neighbor.grid_id for n in open_set):
                        heapq.heappush(open_set, self.ShortestPathNode(neighbor))
        
        return []

    def _reconstruct_path(self, end_node: Node) -> List[Node]:
        """
        Reconstruct path from end node to start node
        
        Args:
            end_node: End node of the path
            
        Returns:
            List[Node]: Path nodes in order from start to end
        """
        path = []
        current = end_node
        
        while current is not None:
            path.append(current)
            current = current.parent
            
        return path[::-1]  # Reverse path to start-end order

    def _create_path_result(self, path: List[Node], start_id: int, end_id: int, hour: int) -> Dict:
        """
        Create path result dictionary
        
        Args:
            path: Path nodes
            start_id: Starting grid ID
            end_id: Target grid ID
            hour: Time slot
            
        Returns:
            Dict: Path result information
        """
        path_length = len(path) - 1
        min_distance = chebyshev_distance(path[0], path[-1])
        max_allowed_distance = int(min_distance * PATH_LENGTH_FACTOR)
        total_radiation = sum(node.radiation for node in path)
        min_radiation = min(node.radiation for node in path)
        max_radiation = max(node.radiation for node in path)
        avg_radiation = total_radiation / len(path)
        
        return {
            'hour': hour,
            'start_id': start_id,
            'end_id': end_id,
            'path_length': path_length,
            'min_distance': min_distance,
            'max_allowed_distance': max_allowed_distance,
            'meets_length_constraint': path_length <= max_allowed_distance,
            'total_radiation': total_radiation,
            'min_radiation': min_radiation,
            'max_radiation': max_radiation,
            'avg_radiation': avg_radiation,
            'path': [node.grid_id for node in path],
            'radiation_values': [node.radiation for node in path]
        }

    def _save_batch_results(self, results: Dict[int, List[Dict]], batch_num: int) -> None:
        """
        Save batch results to file
        
        Args:
            results: Results for each time slot
            batch_num: Batch number
        """
        for hour, hour_results in results.items():
            if hour_results:
                df = pd.DataFrame(hour_results)
                output_file = os.path.join(OUTPUT_DIR, f'paths_hour_{hour}_batch_{batch_num}.csv')
                df.to_csv(output_file, index=False)
                print(f"Saved results for hour {hour}:00 to {output_file}")

    def process_all_paths(self, preference: str = 'max_radiation') -> None:
        """
        Process all paths for all time slots
        
        Args:
            preference: Solution preference ('shortest', 'max_radiation', or 'balanced')
        """
        # Get all unique start-end pairs
        unique_paths = self.radiation_map.get_unique_paths()
        total_paths = len(unique_paths)
        
        print(f"\nProcessing all paths...")
        print(f"Total unique paths: {total_paths}")
        print(f"Processing each time slot ({len(TIME_SLOTS)})")
        print(f"Batch size: {BATCH_SIZE}")
        print(f"Using preference mode: {preference}")
        
        # Create process pool
        from multiprocessing import Pool, cpu_count
        num_processes = cpu_count()
        print(f"Using {num_processes} processes for parallel processing")
        
        # Prepare batch data
        batches = []
        for hour in TIME_SLOTS:
            for batch_start in range(0, total_paths, BATCH_SIZE):
                batch_end = min(batch_start + BATCH_SIZE, total_paths)
                batch = unique_paths.iloc[batch_start:batch_end]
                batches.append((hour, batch, batch_start, preference))
        
        # Process batches in parallel
        results = {}
        with Pool(num_processes) as pool:
            for hour, batch_results in pool.imap_unordered(process_batch, batches):
                if hour not in results:
                    results[hour] = []
                results[hour].extend(batch_results)
                
                # Save results periodically
                if len(results[hour]) >= BATCH_SIZE:
                    self._save_batch_results({hour: results[hour]}, len(results[hour])//BATCH_SIZE)
                    results[hour] = []  # Clear saved results
        
        # Save remaining results
        for hour in results:
            if results[hour]:
                self._save_batch_results({hour: results[hour]}, len(results[hour])//BATCH_SIZE)

# For backward compatibility
AStar = PathFinder

def process_batch(batch_data):
    """
    处理一批路径规划任务
    
    Args:
        batch_data: 元组 (hour, batch_df, batch_start, preference)
            - hour: 时间段
            - batch_df: 包含起终点对的DataFrame
            - batch_start: 批次起始索引
            - preference: 路径选择偏好
    
    Returns:
        tuple: (hour, batch_results)
    """
    hour, batch_df, batch_start, preference = batch_data
    batch_results = []
    
    # 创建新的PathFinder实例（因为在多进程中需要独立实例）
    radiation_map = RadiationMap(RADIATION_DATA_FILE)
    pathfinder = PathFinder(radiation_map)
    
    for _, row in batch_df.iterrows():
        start_id, end_id = int(row['s_id']), int(row['e_id'])
        
        # 获取最短路径
        shortest_path = pathfinder._find_shortest_path(start_id, end_id, hour)
        if not shortest_path:
            continue
            
        # 获取优化路径
        optimized_paths = pathfinder.find_path(start_id, end_id, hour)
        if not optimized_paths:
            continue
            
        # 根据偏好选择最终路径
        optimized_path = pathfinder.select_solution(optimized_paths, preference)
        if not optimized_path:
            continue
            
        # 计算路径指标
        shortest_length = len(shortest_path)
        shortest_radiation = sum(node.radiation for node in shortest_path)
        shortest_avg = shortest_radiation / shortest_length
        
        optimized_length = len(optimized_path)
        optimized_radiation = sum(node.radiation for node in optimized_path)
        optimized_avg = optimized_radiation / optimized_length
        
        result = {
            'start_id': start_id,
            'end_id': end_id,
            'shortest_length': shortest_length,
            'shortest_radiation': shortest_radiation,
            'shortest_avg_radiation': shortest_avg,
            'optimized_length': optimized_length,
            'optimized_radiation': optimized_radiation,
            'optimized_avg_radiation': optimized_avg,
            'length_change': ((optimized_length - shortest_length) / shortest_length) * 100,
            'radiation_change': ((optimized_radiation - shortest_radiation) / shortest_radiation) * 100,
            'avg_radiation_change': ((optimized_avg - shortest_avg) / shortest_avg) * 100,
            'path': optimized_path,
            'shortest_path': shortest_path
        }
        
        batch_results.append(result)
    
    return hour, batch_results
