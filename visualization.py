"""
Visualization module, responsible for path and radiation map drawing
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional
from internel.Astar_opt.models import Node
from internel.Astar_opt.radiation_map import RadiationMap
from internel.Astar_opt.config import GRID_SIZE, FIGURE_SIZE, COLORMAP
import pandas as pd

def calculate_path_distance(path):
    """Calculate actual path distance (kilometers)"""
    total_distance = 0
    for i in range(len(path)-1):
        current = path[i]
        next_node = path[i+1]
        
        # Calculate row and column positions for current and next nodes
        current_row = (current.grid_id - 1) // GRID_SIZE
        current_col = (current.grid_id - 1) % GRID_SIZE
        next_row = (next_node.grid_id - 1) // GRID_SIZE
        next_col = (next_node.grid_id - 1) % GRID_SIZE
        
        # Determine if movement is straight or diagonal
        if current_row == next_row or current_col == next_col:
            distance = 1.0  # Straight movement: 1km
        else:
            distance = 1.414  # Diagonal movement: √2 km
            
        total_distance += distance
    return total_distance

def visualize_paths(radiation_map: RadiationMap, shortest_path: Optional[List[Node]] = None, 
                   optimized_path: Optional[List[Node]] = None, hour: int = 6,
                   start_id: int = None, end_id: int = None):
    """
    Visualize radiation map with shortest and optimized paths
    
    Args:
        radiation_map: RadiationMap object
        shortest_path: List of nodes for shortest path
        optimized_path: List of nodes for optimized path
        hour: Hour of the day (6-19)
        start_id: Starting grid ID
        end_id: Ending grid ID
    """
    if radiation_map.data is None:
        raise ValueError("Data not loaded")

    # Create grid matrix
    grid_matrix = np.zeros((GRID_SIZE, GRID_SIZE))
    
    # Get radiation values for the specified hour
    radiation_col = f'radiation_{hour}'
    radiation_values = np.array([float(val) for val in radiation_map.data[radiation_col]])
    
    # Fill grid matrix for the specified hour
    for grid_id, node in radiation_map.grids[hour].items():
        row_idx = (grid_id - 1) // GRID_SIZE
        col_idx = (grid_id - 1) % GRID_SIZE
        if 0 <= row_idx < GRID_SIZE and 0 <= col_idx < GRID_SIZE:
            grid_matrix[row_idx, col_idx] = node.radiation

    # Calculate statistics
    stats = {
        'min': np.min(grid_matrix),
        'max': np.max(grid_matrix),
        'mean': np.mean(grid_matrix),
        'std': np.std(grid_matrix),
        'p5': np.percentile(grid_matrix, 5),
        'p95': np.percentile(grid_matrix, 95)
    }

    # Create figure
    plt.figure(figsize=FIGURE_SIZE)
    
    # Create heatmap with enhanced contrast
    ax = sns.heatmap(grid_matrix,
                    cmap='RdYlBu_r',     # Red-Yellow-Blue color scheme
                    square=True,       
                    cbar_kws={
                        'label': f'Radiation Level ({hour:02d}:00)',
                        'ticks': np.linspace(stats['p5'], stats['p95'], 20)  # 20 ticks
                    },
                    xticklabels=False,
                    yticklabels=False,
                    vmin=stats['p5'],    # Use 5th percentile
                    vmax=stats['p95'])    # Use 95th percentile
    
    # Add grid lines
    ax.hlines(y=np.arange(GRID_SIZE+1), xmin=0, xmax=GRID_SIZE, colors='black', alpha=0.2)
    ax.vlines(x=np.arange(GRID_SIZE+1), ymin=0, ymax=GRID_SIZE, colors='black', alpha=0.2)
    
    def plot_path(path, color, linestyle, label, offset=0.0):
        """
        Plot path with optional offset
        
        Args:
            path: List of path nodes
            color: Path color
            linestyle: Line style
            label: Legend label
            offset: Path offset (-0.5 to 0.5)
        """
        if path:
            path_x = []
            path_y = []
            for node in path:
                grid_id = node.grid_id
                row_idx = (grid_id - 1) // GRID_SIZE
                col_idx = (grid_id - 1) % GRID_SIZE
                # Add offset to coordinates
                path_x.append(col_idx + 0.5 + offset)
                path_y.append(row_idx + 0.5 + offset)
            plt.plot(path_x, path_y, color=color, linestyle=linestyle, 
                    linewidth=3, label=label, marker='o', markersize=8)
    
    # Plot paths
    if shortest_path:
        plot_path(shortest_path, 'lime', '-', 'Shortest Path', offset=0.0)
    if optimized_path:
        plot_path(optimized_path, 'blue', '--', 'Optimized Path', offset=0.0)
    
    # Add start and end markers
    if shortest_path:
        # Get start and end coordinates
        start_row = (start_id - 1) // GRID_SIZE
        start_col = (start_id - 1) % GRID_SIZE
        end_row = (end_id - 1) // GRID_SIZE
        end_col = (end_id - 1) % GRID_SIZE
        
        # Plot start point (green star)
        plt.plot(start_col + 0.5, start_row + 0.5, 'g*', markersize=15, label='Start Point', zorder=10)
        # Plot end point (red star)
        plt.plot(end_col + 0.5, end_row + 0.5, 'r*', markersize=15, label='End Point', zorder=10)
    
    # Calculate and display path statistics
    if shortest_path and optimized_path:
        shortest_length = calculate_path_distance(shortest_path)
        optimized_length = calculate_path_distance(optimized_path)
        shortest_radiation = sum(node.radiation for node in shortest_path)
        optimized_radiation = sum(node.radiation for node in optimized_path)
        
        # Calculate average radiation per kilometer
        shortest_avg = shortest_radiation / shortest_length
        optimized_avg = optimized_radiation / optimized_length

        # Calculate percentage increases
        length_increase = ((optimized_length - shortest_length) / shortest_length) * 100
        radiation_increase = ((optimized_radiation - shortest_radiation) / shortest_radiation) * 100
        
        # Create detailed statistics text
        stats_text = (
            f'Shortest Path: {shortest_length:.2f} km, {shortest_radiation:.2f} radiation, avg: {shortest_avg:.2f} W/m²\n'
            f'Optimized Path: {optimized_length:.2f} km, {optimized_radiation:.2f} radiation, avg: {optimized_avg:.2f} W/m²\n'
            f'Comparison: Length +{length_increase:.2f}%, Radiation +{radiation_increase:.2f}%'
        )
        
        # Add statistics to title
        title = (f'Beijing Radiation Grid Map ({hour:02d}:00)\n'
                f'Radiation Statistics:\n'
                f'Min: {stats["min"]:.2f}, Max: {stats["max"]:.2f}, '
                f'Mean: {stats["mean"]:.2f}, Std: {stats["std"]:.2f}\n'
                f'\n{stats_text}')
        plt.title(title, fontsize=12, pad=20)
    else:
        # Show basic statistics if no paths
        title = (f'Beijing Radiation Grid Map ({hour:02d}:00)\n'
                f'Radiation Statistics:\n'
                f'Min: {stats["min"]:.2f}, Max: {stats["max"]:.2f}, '
                f'Mean: {stats["mean"]:.2f}, Std: {stats["std"]:.2f}')
        plt.title(title, fontsize=12, pad=20)
    
    plt.xlabel('Grid Column (West → East)', fontsize=10)
    plt.ylabel('Grid Row (North → South)', fontsize=10)
    
    plt.legend(bbox_to_anchor=(1.15, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

def visualize_radiation_trend(radiation_map: RadiationMap):
    """
    Visualize radiation trend from 6:00 to 19:00 using seaborn
    
    Args:
        radiation_map: RadiationMap object containing radiation data
    """
    if radiation_map.data is None:
        raise ValueError("Data not loaded")
    
    # Prepare data
    time_slots = range(6, 20)  # 6:00-19:00
    data = []
    
    for hour in time_slots:
        radiation_col = f'radiation_{hour}'
        if radiation_col in radiation_map.data.columns:
            values = radiation_map.data[radiation_col].astype(float)
            data.append({
                'hour': hour,
                'radiation_mean': values.mean(),
                'radiation_std': values.std()
            })
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    # Set seaborn style
    sns.set_style("whitegrid")
    sns.set_palette("husl")
    
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Plot main curve
    ax = sns.lineplot(data=df, x='hour', y='radiation_mean', 
                     linewidth=2.5, label='Average Radiation')
    
    # Add confidence interval
    plt.fill_between(df['hour'],
                    df['radiation_mean'] - df['radiation_std'],
                    df['radiation_mean'] + df['radiation_std'],
                    alpha=0.2, label='±1 Std Dev')
    
    # Find max and min values
    max_row = df.loc[df['radiation_mean'].idxmax()]
    min_row = df.loc[df['radiation_mean'].idxmin()]
    
    # Mark max and min points
    sns.scatterplot(x=[max_row['hour']], y=[max_row['radiation_mean']], 
                   color='red', s=200, marker='*', label='Maximum')
    sns.scatterplot(x=[min_row['hour']], y=[min_row['radiation_mean']], 
                   color='green', s=200, marker='*', label='Minimum')
    
    # Add annotations
    plt.annotate(f'Max: {max_row["radiation_mean"]:.2f}',
                xy=(max_row['hour'], max_row['radiation_mean']),
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='gray', alpha=0.8),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2'))
    
    plt.annotate(f'Min: {min_row["radiation_mean"]:.2f}',
                xy=(min_row['hour'], min_row['radiation_mean']),
                xytext=(10, -10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='gray', alpha=0.8),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=-0.2'))
    
    # Set figure properties
    plt.title('Daily Radiation Level Variation in Beijing\n(6:00-19:00)', 
             fontsize=14, pad=20)
    plt.xlabel('Hour of Day', fontsize=12)
    plt.ylabel('Average Radiation Level', fontsize=12)
    
    # Set x-axis ticks
    plt.xticks(time_slots, [f'{hour}:00' for hour in time_slots], rotation=45)
    
    # Optimize legend
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left',
              frameon=True, fancybox=True, shadow=True)
    
    # Adjust layout
    plt.tight_layout()
    
    # Print statistics
    print("\n=== Radiation Statistics ===")
    print(f"Peak radiation time: {int(max_row['hour'])}:00 (Average: {max_row['radiation_mean']:.2f})")
    print(f"Minimum radiation time: {int(min_row['hour'])}:00 (Average: {min_row['radiation_mean']:.2f})")
    
    plt.show()
