import pandas as pd
from typing import List, Dict

def save_path_results(results: List[Dict], hour: int, output_file: str = None):
    """
    Save path evaluation results to CSV file
    
    Args:
        results: List containing path evaluation results
        hour: Evaluation time point
        output_file: Output filename, defaults to f'path_results_{hour}h.csv'
    """
    if output_file is None:
        output_file = f'path_results_{hour}h.csv'
    
    # Prepare data
    data = []
    for result in results:
        shortest_path = result['shortest_path']
        optimized_path = result['path']
        
        # Calculate path metrics
        shortest_length = len(shortest_path)
        shortest_radiation = sum(node.radiation for node in shortest_path)
        optimized_length = len(optimized_path)
        optimized_radiation = sum(node.radiation for node in optimized_path)
        
        # Calculate differences
        length_diff = optimized_length - shortest_length
        radiation_percent_diff = ((optimized_radiation - shortest_radiation) / shortest_radiation) * 100
        
        data.append({
            's_id': result['start_id'],
            'e_id': result['end_id'],
            'shortest_length': shortest_length,
            'shortest_radiation': shortest_radiation,
            'optimized_length': optimized_length,
            'optimized_radiation': optimized_radiation,
            'length_diff': length_diff,
            'radiation_percent_diff': radiation_percent_diff
        })
    
    # Save to CSV file
    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)