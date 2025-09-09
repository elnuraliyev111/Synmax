"""
Unit tests for Data Agent components
Run with: python -m pytest tests/
"""

import unittest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

class TestDataProcessor(unittest.TestCase):
    """Test DataProcessor functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        from data_processor import DataProcessor
        self.processor = DataProcessor()
    
    def test_csv_loading(self):
        """Test CSV file loading"""
        # Create sample CSV data
        sample_data = pd.DataFrame({
            'id': [1, 2, 3],
            'name': ['Alice', 'Bob', 'Charlie'],
            'value': [10.5, 20.3, 15.7]
        })
        
        # This would normally test file loading
        # For now, just test data preprocessing
        processed = self.processor._preprocess_data(sample_data)
        
        self.assertIsInstance(processed, pd.DataFrame)
        self.assertEqual(len(processed), 3)
    
    def test_type_inference(self):
        """Test data type inference"""
        sample_data = pd.DataFrame({
            'numeric_str': ['1.5', '2.7', '3.1'],
            'date_str': ['2023-01-01', '2023-01-02', '2023-01-03'],
            'category': ['A', 'B', 'A']
        })
        
        processed = self.processor._infer_types(sample_data)
        
        # Should convert numeric strings to float
        self.assertTrue(pd.api.types.is_numeric_dtype(processed['numeric_str']))

class TestQueryPlanner(unittest.TestCase):
    """Test QueryPlanner functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Mock LLM interface
        mock_llm = Mock()
        mock_llm.plan_query.return_value = {
            'analysis_type': 'descriptive',
            'columns_needed': ['col1', 'col2'],
            'methods': ['summary_statistics']
        }
        
        from query_planner import QueryPlanner
        self.planner = QueryPlanner(mock_llm)
    
    def test_pattern_matching(self):
        """Test query pattern matching"""
        sample_df = pd.DataFrame({
            'col1': [1, 2, 3],
            'col2': [4, 5, 6]
        })
        
        # Test descriptive query
        plan = self.planner._quick_pattern_match(
            "show me summary statistics", 
            self.planner._get_dataset_info(sample_df)
        )
        
        self.assertIsNotNone(plan)
        self.assertEqual(plan['analysis_type'], 'descriptive')

class TestDataAnalyzer(unittest.TestCase):
    """Test DataAnalyzer functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        from analyzer import DataAnalyzer
        self.analyzer = DataAnalyzer()
    
    def test_descriptive_analysis(self):
        """Test descriptive analysis"""
        sample_df = pd.DataFrame({
            'numeric1': [1, 2, 3, 4, 5],
            'numeric2': [10, 20, 30, 40, 50],
            'category': ['A', 'B', 'A', 'B', 'A']
        })
        
        plan = {
            'analysis_type': 'descriptive',
            'columns_needed': ['numeric1', 'numeric2'],
            'methods': ['summary_statistics']
        }
        
        results = self.analyzer.execute_analysis(sample_df, plan)
        
        self.assertIn('descriptive_statistics', results)
        self.assertEqual(results['analysis_type'], 'descriptive')
    
    def test_correlation_analysis(self):
        """Test correlation analysis"""
        # Create correlated data
        np.random.seed(42)
        x = np.random.randn(100)
        y = x + np.random.randn(100) * 0.1  # Strong correlation
        
        sample_df = pd.DataFrame({
            'x': x,
            'y': y,
            'z': np.random.randn(100)  # Uncorrelated
        })
        
        plan = {
            'analysis_type': 'correlation',
            'columns_needed': ['x', 'y', 'z'],
            'methods': ['pearson_correlation']
        }
        
        results = self.analyzer.execute_analysis(sample_df, plan)
        
        self.assertIn('pearson_correlation', results)
        self.assertIn('strong_correlations', results)

if __name__ == '__main__':
    unittest.main()
