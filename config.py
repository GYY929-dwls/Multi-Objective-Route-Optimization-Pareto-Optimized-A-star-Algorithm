"""
Configuration module for storing global parameters
"""

import os

# Grid configuration
GRID_SIZE = 30
TOTAL_GRIDS = GRID_SIZE * GRID_SIZE

# Time slot configuration
TIME_SLOTS = range(6, 20)  # Time periods from 6:00 to 19:00
RADIATION_COLUMNS = [f'radiation_{hour}' for hour in TIME_SLOTS]

# Batch processing settings
BATCH_SIZE = 100  # Number of paths per batch

# Path optimization parameters
PATH_LENGTH_FACTOR = 1.2  # Maximum allowed path length = shortest distance * PATH_LENGTH_FACTOR
RADIATION_FACTOR = 1.1    # Radiation enhancement factor (minimum required radiation = shortest path radiation * factor)

# Base path configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# File path configuration
RADIATION_DATA_FILE = os.path.join(DATA_DIR, 'grid_radiation_formatted.csv')

# Visualization configuration
FIGURE_SIZE = (15, 12)
COLORMAP = 'RdYlBu_r'

# Output configuration
OUTPUT_DIR = 'results'  # Results output directory

# Runtime variables
CURRENT_HOUR = None  # Current evaluation time period
MAX_RAD_HOUR = None  # Peak radiation time period
MIN_RAD_HOUR = None  # Lowest radiation time period
