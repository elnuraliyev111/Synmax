"""
Configuration settings for Data Agent
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
SRC_DIR = PROJECT_ROOT / "src"

# Dataset configuration
GOOGLE_DRIVE_FILE_ID = "109vhmnSLN3oofjFdyb58l_rUZRa0d6C8"
DEFAULT_DATASET_NAME = "dataset.csv"

# LLM Configuration
OPENAI_MODEL = "gpt-4o-mini"  # Fast and cost-effective
ANTHROPIC_MODEL = "claude-3-haiku-20240307"  # Fast and capable
MAX_TOKENS = 2000
TEMPERATURE = 0.1  # Low temperature for consistent, factual responses

# Analysis configuration
MAX_COLUMNS_FOR_ANALYSIS = 20  # Limit columns to prevent overwhelming analysis
MAX_CORRELATION_PAIRS = 50  # Limit correlation pairs for performance
OUTLIER_THRESHOLD_ZSCORE = 3  # Z-score threshold for statistical outliers
OUTLIER_THRESHOLD_IQR = 1.5  # IQR multiplier for outlier detection

# Clustering configuration
MAX_CLUSTERS_TO_TEST = 8
MIN_CLUSTER_SIZE = 5
SILHOUETTE_THRESHOLD = 0.3  # Minimum silhouette score for good clustering

# Performance settings
CHUNK_SIZE = 10000  # For large datasets
MAX_MEMORY_MB = 1000  # Maximum memory usage in MB

# Visualization settings
FIGURE_SIZE = (10, 6)
DPI = 100
MAX_CATEGORIES_IN_PLOT = 20

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

def get_api_key(provider: str) -> str:
    """Get API key for specified provider"""
    if provider.lower() == "openai":
        return os.getenv("OPENAI_API_KEY", "")
    elif provider.lower() == "anthropic":
        return os.getenv("ANTHROPIC_API_KEY", "")
    else:
        raise ValueError(f"Unknown provider: {provider}")

def get_preferred_provider() -> str:
    """Get preferred LLM provider from environment or default"""
    provider = os.getenv("DEFAULT_LLM_PROVIDER", "").lower()
    
    if provider in ["openai", "anthropic"]:
        return provider
    
    # Auto-detect based on available keys
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    elif os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    else:
        return "openai"  # Default preference
