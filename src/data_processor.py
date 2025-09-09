"""
Data Processor - Handles data loading, cleaning, and preprocessing
"""

import pandas as pd
import numpy as np
import gdown
import os
from pathlib import Path
from typing import Optional, Dict, Any
import requests
from urllib.parse import urlparse
import warnings

warnings.filterwarnings('ignore')

class DataProcessor:
    """Handles all data loading and preprocessing operations"""
    
    def __init__(self):
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)
        
        # Google Drive file ID for the target dataset
        self.google_drive_id = "109vhmnSLN3oofjFdyb58l_rUZRa0d6C8"
        self.default_filename = "dataset.csv"
    
    def load_data(self, file_path: Optional[str] = None) -> Optional[pd.DataFrame]:
        """
        Load dataset from file path or auto-download
        
        Args:
            file_path: Path to dataset file, None for auto-download
            
        Returns:
            pandas DataFrame or None if failed
        """
        try:
            if file_path is None:
                # Auto-download from Google Drive
                file_path = self._download_dataset()
                if file_path is None:
                    return None
            
            # Determine file type and load accordingly
            file_ext = Path(file_path).suffix.lower()
            
            if file_ext == '.csv':
                # Try different encodings and separators
                df = self._load_csv(file_path)
            elif file_ext in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path)
            elif file_ext == '.json':
                df = pd.read_json(file_path)
            elif file_ext == '.parquet':
                df = self._load_parquet(file_path)
            else:
                # Try CSV as default
                df = self._load_csv(file_path)
            
            if df is not None:
                df = self._preprocess_data(df)
            
            return df
            
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            return None
    
    def _load_csv(self, file_path: str) -> Optional[pd.DataFrame]:
        """Load CSV file with robust error handling"""
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
        separators = [',', ';', '\t', '|']
        
        for encoding in encodings:
            for sep in separators:
                try:
                    df = pd.read_csv(file_path, encoding=encoding, sep=sep)
                    # Check if we got reasonable data
                    if len(df.columns) > 1 and len(df) > 0:
                        return df
                except:
                    continue
        
        # Last resort - try with python engine
        try:
            return pd.read_csv(file_path, engine='python', encoding='utf-8')
        except:
            return None
    
    def _load_parquet(self, file_path: str) -> Optional[pd.DataFrame]:
        """Load Parquet file with memory-efficient handling for large datasets"""
        try:
            import pyarrow.parquet as pq
            
            # First, check the file size and row count
            parquet_file = pq.ParquetFile(file_path)
            total_rows = parquet_file.metadata.num_rows
            
            print(f"Parquet file has {total_rows:,} rows")
            
            # If dataset is very large (>1M rows), sample it
            if total_rows > 1_000_000:
                print(f"Large dataset detected ({total_rows:,} rows). Sampling for analysis...")
                
                # Calculate sample size (aim for 100k-500k rows max)
                if total_rows > 10_000_000:
                    sample_size = 100_000
                elif total_rows > 5_000_000:
                    sample_size = 200_000
                else:
                    sample_size = 500_000
                
                # Read in chunks and sample
                chunk_size = 50_000
                sampled_chunks = []
                rows_collected = 0
                
                for batch in parquet_file.iter_batches(batch_size=chunk_size):
                    if rows_collected >= sample_size:
                        break
                    
                    chunk_df = batch.to_pandas()
                    
                    # Sample from this chunk
                    sample_fraction = min(1.0, (sample_size - rows_collected) / len(chunk_df))
                    if sample_fraction < 1.0:
                        chunk_sample = chunk_df.sample(frac=sample_fraction, random_state=42)
                    else:
                        chunk_sample = chunk_df
                    
                    sampled_chunks.append(chunk_sample)
                    rows_collected += len(chunk_sample)
                
                df = pd.concat(sampled_chunks, ignore_index=True)
                print(f"Sampled {len(df):,} rows for analysis")
                
            else:
                # Load normally for smaller datasets
                df = pd.read_parquet(file_path)
                print(f"Loaded full dataset: {len(df):,} rows")
            
            return df
            
        except ImportError:
            # Fallback to pandas if pyarrow not available
            try:
                df = pd.read_parquet(file_path)
                return df
            except Exception as e:
                print(f"Error loading parquet file: {str(e)}")
                return None
        except Exception as e:
            print(f"Error loading parquet file: {str(e)}")
            return None
    
    def _download_dataset(self) -> Optional[str]:
        """Download dataset from Google Drive"""
        try:
            output_path = self.data_dir / self.default_filename
            
            # Check if already downloaded
            if output_path.exists():
                print(f"Dataset already exists at {output_path}")
                return str(output_path)
            
            # Download using gdown
            url = f"https://drive.google.com/uc?id={self.google_drive_id}"
            gdown.download(url, str(output_path), quiet=False)
            
            if output_path.exists() and output_path.stat().st_size > 0:
                print(f"Dataset downloaded to {output_path}")
                return str(output_path)
            else:
                print("Download failed or file is empty")
                return None
                
        except Exception as e:
            print(f"Download error: {str(e)}")
            return None
    
    def _preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess and clean the dataset"""
        print("Preprocessing data...")
        
        # Make a copy to avoid modifying original
        df = df.copy()
        
        # For very large datasets, limit preprocessing to avoid memory issues
        if len(df) > 500_000:
            print("Large dataset - using memory-efficient preprocessing...")
        
        # Remove completely empty rows and columns
        df = df.dropna(how='all').dropna(axis=1, how='all')
        
        # Clean column names
        df.columns = df.columns.astype(str)
        df.columns = [col.strip().replace(' ', '_').replace('-', '_') for col in df.columns]
        
        # Infer and convert data types
        df = self._infer_types(df)
        
        return df
    
    def _infer_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Intelligently infer and convert data types"""
        print("Inferring data types...")
        
        # For large datasets, sample for type inference to save memory
        if len(df) > 100_000:
            sample_df = df.sample(n=10_000, random_state=42)
        else:
            sample_df = df
        
        for col in df.columns:
            # Skip if already datetime
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                continue
                
            # Try to convert to datetime (using sample for detection)
            if self._is_datetime_column(sample_df[col]):
                try:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
                    continue
                except:
                    pass
            
            # Try to convert to numeric
            if df[col].dtype == 'object':
                # Clean numeric strings
                clean_col = df[col].astype(str).str.replace(r'[,$%]', '', regex=True)
                clean_col = clean_col.replace(['', 'nan', 'null', 'None'], np.nan)
                
                # Try numeric conversion
                numeric_col = pd.to_numeric(clean_col, errors='coerce')
                
                # If most values converted successfully, use numeric
                if numeric_col.notna().sum() / len(df) > 0.8:
                    df[col] = numeric_col
                    continue
            
            # Convert to categorical if low cardinality
            if df[col].dtype == 'object' and df[col].nunique() / len(df) < 0.1:
                df[col] = df[col].astype('category')
        
        return df
    
    def _is_datetime_column(self, series: pd.Series) -> bool:
        """Check if a series looks like datetime data"""
        if series.dtype != 'object':
            return False
        
        # Sample a few non-null values
        sample = series.dropna().head(10)
        if len(sample) == 0:
            return False
        
        datetime_indicators = [
            'date', 'time', 'created', 'updated', 'timestamp', 
            'year', 'month', 'day'
        ]
        
        # Check column name
        col_name = str(series.name).lower()
        if any(indicator in col_name for indicator in datetime_indicators):
            return True
        
        # Check values format
        datetime_patterns = [
            r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
            r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
            r'\d{2}-\d{2}-\d{4}',  # MM-DD-YYYY
        ]
        
        sample_str = ' '.join(sample.astype(str))
        import re
        for pattern in datetime_patterns:
            if re.search(pattern, sample_str):
                return True
        
        return False
    
    def get_data_overview(self, df: pd.DataFrame) -> str:
        """Generate a comprehensive data overview"""
        overview = []
        
        # Basic info
        overview.append(f"📊 Dataset Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
        overview.append(f"💾 Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
        
        # Column types
        type_counts = df.dtypes.value_counts()
        overview.append(f"\n📋 Column Types:")
        for dtype, count in type_counts.items():
            overview.append(f"  • {dtype}: {count} columns")
        
        # Missing values
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(1)
        cols_with_missing = missing[missing > 0]
        
        if len(cols_with_missing) > 0:
            overview.append(f"\n⚠️  Missing Values:")
            for col in cols_with_missing.head(5).index:
                overview.append(f"  • {col}: {missing[col]:,} ({missing_pct[col]}%)")
            if len(cols_with_missing) > 5:
                overview.append(f"  • ... and {len(cols_with_missing) - 5} more columns")
        else:
            overview.append(f"\n✅ No missing values detected")
        
        # Numeric columns summary
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            overview.append(f"\n🔢 Numeric Columns ({len(numeric_cols)}):")
            for col in numeric_cols[:3]:
                stats = df[col].describe()
                overview.append(f"  • {col}: {stats['min']:.2f} to {stats['max']:.2f} (mean: {stats['mean']:.2f})")
            if len(numeric_cols) > 3:
                overview.append(f"  • ... and {len(numeric_cols) - 3} more")
        
        # Categorical columns
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(cat_cols) > 0:
            overview.append(f"\n📝 Categorical Columns ({len(cat_cols)}):")
            for col in cat_cols[:3]:
                unique_count = df[col].nunique()
                overview.append(f"  • {col}: {unique_count} unique values")
            if len(cat_cols) > 3:
                overview.append(f"  • ... and {len(cat_cols) - 3} more")
        
        # Date columns
        date_cols = df.select_dtypes(include=['datetime64']).columns
        if len(date_cols) > 0:
            overview.append(f"\n📅 Date Columns ({len(date_cols)}):")
            for col in date_cols:
                date_range = f"{df[col].min()} to {df[col].max()}"
                overview.append(f"  • {col}: {date_range}")
        
        return '\n'.join(overview)
    
    def get_column_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get detailed column information for analysis"""
        info = {}
        
        for col in df.columns:
            col_info = {
                'name': col,
                'dtype': str(df[col].dtype),
                'null_count': df[col].isnull().sum(),
                'null_percentage': df[col].isnull().sum() / len(df) * 100,
                'unique_count': df[col].nunique(),
                'is_numeric': pd.api.types.is_numeric_dtype(df[col]),
                'is_datetime': pd.api.types.is_datetime64_any_dtype(df[col]),
                'is_categorical': pd.api.types.is_categorical_dtype(df[col]) or 
                               (df[col].dtype == 'object' and df[col].nunique() / len(df) < 0.1)
            }
            
            if col_info['is_numeric']:
                stats = df[col].describe()
                col_info.update({
                    'min': stats['min'],
                    'max': stats['max'],
                    'mean': stats['mean'],
                    'std': stats['std'],
                    'median': stats['50%']
                })
            
            info[col] = col_info
        
        return info
