"""
Query Planner - Translates natural language queries into analysis plans
"""

import pandas as pd
from typing import Dict, Any, List, Optional
import re
from llm_interface import LLMInterface

class QueryPlanner:
    """Plans analysis strategies based on natural language queries"""
    
    def __init__(self, llm_interface: LLMInterface):
        self.llm = llm_interface
        
        # Query pattern matching for faster processing
        self.patterns = {
            'descriptive': [
                r'how many|count|number of|total|sum|average|mean|median',
                r'describe|summary|overview|statistics|distribution',
                r'what is|show me|tell me about'
            ],
            'correlation': [
                r'correlat|relationship|connect|associate|depend',
                r'related to|linked to|influence|affect',
                r'vs|versus|compared to|against'
            ],
            'clustering': [
                r'cluster|group|segment|pattern|similar',
                r'categories|types|kinds|classification',
                r'find groups|identify segments'
            ],
            'anomaly': [
                r'outlier|anomal|unusual|strange|weird|odd',
                r'abnormal|exception|irregular|deviat',
                r'find outliers|detect anomalies'
            ],
            'time_series': [
                r'trend|over time|temporal|seasonal|time series',
                r'change|evolution|progression|growth|decline',
                r'before|after|during|period|timeframe'
            ],
            'causal': [
                r'cause|effect|impact|influence|drive|lead to',
                r'because|due to|result|consequence|factor',
                r'why|reason|explain|behind|responsible'
            ]
        }
    
    def plan_analysis(self, query: str, df: pd.DataFrame) -> Optional[Dict[str, Any]]:
        """
        Create analysis plan based on natural language query
        
        Args:
            query: User's natural language query
            df: Dataset to analyze
            
        Returns:
            Analysis plan dictionary or None if planning fails
        """
        try:
            # Get dataset information
            data_info = self._get_dataset_info(df)
            
            # Quick pattern matching for common queries
            quick_plan = self._quick_pattern_match(query, data_info)
            if quick_plan:
                return quick_plan
            
            # Use LLM for complex query planning
            llm_plan = self.llm.plan_query(query, data_info)
            
            # Validate and enhance the plan
            validated_plan = self._validate_plan(llm_plan, data_info)
            
            return validated_plan
            
        except Exception as e:
            print(f"Error in query planning: {str(e)}")
            # Return a basic fallback plan
            return self._create_fallback_plan(query, df)
    
    def _get_dataset_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Extract dataset information for planning"""
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        date_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
        
        # Try to detect additional date columns
        for col in df.columns:
            if col not in date_cols and df[col].dtype == 'object':
                if any(word in col.lower() for word in ['date', 'time', 'created', 'updated']):
                    try:
                        test_convert = pd.to_datetime(df[col].dropna().head(100), errors='coerce')
                        if test_convert.notna().sum() > 50:  # If more than 50% convert successfully
                            date_cols.append(col)
                    except:
                        pass
        
        return {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'numeric_columns': numeric_cols,
            'categorical_columns': categorical_cols,
            'date_columns': date_cols,
            'total_records': len(df),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2
        }
    
    def _quick_pattern_match(self, query: str, data_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Quick pattern matching for common query types"""
        query_lower = query.lower()
        
        # Check each pattern category
        for analysis_type, patterns in self.patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    return self._create_pattern_plan(analysis_type, query, data_info)
        
        return None
    
    def _create_pattern_plan(self, analysis_type: str, query: str, data_info: Dict[str, Any]) -> Dict[str, Any]:
        """Create analysis plan based on detected pattern"""
        
        # Extract column references from query
        mentioned_columns = self._extract_column_references(query, data_info['columns'])
        
        # Default to all relevant columns if none mentioned
        if not mentioned_columns:
            if analysis_type in ['correlation', 'clustering', 'anomaly']:
                mentioned_columns = data_info['numeric_columns'][:5]  # Limit to 5 for performance
            elif analysis_type == 'time_series':
                mentioned_columns = data_info['numeric_columns'][:3] + data_info['date_columns']
            else:
                mentioned_columns = (data_info['numeric_columns'][:3] + 
                                   data_info['categorical_columns'][:2])
        
        plan = {
            'analysis_type': analysis_type,
            'columns_needed': mentioned_columns,
            'methods': self._get_methods_for_type(analysis_type),
            'statistical_tests': self._get_tests_for_type(analysis_type),
            'visualizations': self._get_viz_for_type(analysis_type),
            'complexity': self._assess_complexity(analysis_type, mentioned_columns, data_info),
            'explanation': f"Pattern-matched plan for {analysis_type} analysis",
            'query_keywords': self._extract_keywords(query)
        }
        
        return plan
    
    def _extract_column_references(self, query: str, columns: List[str]) -> List[str]:
        """Extract column names mentioned in the query"""
        mentioned = []
        query_lower = query.lower()
        
        for col in columns:
            # Check exact match
            if col.lower() in query_lower:
                mentioned.append(col)
                continue
            
            # Check partial match (for multi-word columns)
            col_words = col.lower().replace('_', ' ').split()
            if len(col_words) > 1:
                if all(word in query_lower for word in col_words):
                    mentioned.append(col)
        
        return mentioned
    
    def _get_methods_for_type(self, analysis_type: str) -> List[str]:
        """Get appropriate methods for each analysis type"""
        method_map = {
            'descriptive': ['summary_statistics', 'value_counts', 'distribution_analysis'],
            'correlation': ['pearson_correlation', 'spearman_correlation', 'correlation_matrix'],
            'clustering': ['kmeans', 'dbscan', 'hierarchical_clustering'],
            'anomaly': ['isolation_forest', 'statistical_outliers', 'iqr_method'],
            'time_series': ['trend_analysis', 'seasonality_detection', 'moving_averages'],
            'causal': ['correlation_analysis', 'partial_correlation', 'independence_tests']
        }
        return method_map.get(analysis_type, ['summary_statistics'])
    
    def _get_tests_for_type(self, analysis_type: str) -> List[str]:
        """Get statistical tests for each analysis type"""
        test_map = {
            'descriptive': ['normality_test', 'basic_statistics'],
            'correlation': ['pearson_test', 'spearman_test'],
            'clustering': ['silhouette_analysis', 'elbow_method'],
            'anomaly': ['grubbs_test', 'dixon_test'],
            'time_series': ['stationarity_test', 'trend_test'],
            'causal': ['independence_test', 'partial_correlation_test']
        }
        return test_map.get(analysis_type, [])
    
    def _get_viz_for_type(self, analysis_type: str) -> List[str]:
        """Get visualization recommendations for each analysis type"""
        viz_map = {
            'descriptive': ['histogram', 'box_plot', 'summary_table'],
            'correlation': ['correlation_heatmap', 'scatter_matrix'],
            'clustering': ['cluster_plot', 'silhouette_plot'],
            'anomaly': ['outlier_plot', 'box_plot'],
            'time_series': ['line_plot', 'trend_plot'],
            'causal': ['scatter_plot', 'regression_plot']
        }
        return viz_map.get(analysis_type, ['summary_table'])
    
    def _assess_complexity(self, analysis_type: str, columns: List[str], data_info: Dict[str, Any]) -> str:
        """Assess query complexity"""
        n_cols = len(columns)
        n_rows = data_info['total_records']
        
        # Complexity factors
        if analysis_type in ['clustering', 'causal'] or n_cols > 10:
            return 'complex'
        elif analysis_type in ['correlation', 'anomaly'] or n_cols > 5:
            return 'medium'
        else:
            return 'simple'
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extract important keywords from query"""
        # Remove common stop words and extract meaningful terms
        stop_words = {'the', 'is', 'are', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'a', 'an'}
        
        words = re.findall(r'\b\w+\b', query.lower())
        keywords = [word for word in words if word not in stop_words and len(word) > 2]
        
        return keywords[:10]  # Limit to top 10 keywords
    
    def _validate_plan(self, plan: Dict[str, Any], data_info: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and enhance LLM-generated plan"""
        if not isinstance(plan, dict):
            return self._create_default_plan(data_info)
        
        # Ensure required fields exist
        required_fields = ['analysis_type', 'columns_needed', 'methods']
        for field in required_fields:
            if field not in plan:
                plan[field] = self._get_default_value(field, data_info)
        
        # Validate columns exist in dataset
        available_columns = data_info['columns']
        plan['columns_needed'] = [col for col in plan['columns_needed'] if col in available_columns]
        
        # If no valid columns, use defaults
        if not plan['columns_needed']:
            if plan['analysis_type'] in ['correlation', 'clustering', 'anomaly']:
                plan['columns_needed'] = data_info['numeric_columns'][:5]
            else:
                plan['columns_needed'] = data_info['numeric_columns'][:3] + data_info['categorical_columns'][:2]
        
        # Ensure methods are appropriate for analysis type
        if not plan.get('methods'):
            plan['methods'] = self._get_methods_for_type(plan['analysis_type'])
        
        # Add missing optional fields
        if 'statistical_tests' not in plan:
            plan['statistical_tests'] = self._get_tests_for_type(plan['analysis_type'])
        
        if 'visualizations' not in plan:
            plan['visualizations'] = self._get_viz_for_type(plan['analysis_type'])
        
        if 'complexity' not in plan:
            plan['complexity'] = self._assess_complexity(
                plan['analysis_type'], 
                plan['columns_needed'], 
                data_info
            )
        
        return plan
    
    def _get_default_value(self, field: str, data_info: Dict[str, Any]) -> Any:
        """Get default value for missing plan fields"""
        defaults = {
            'analysis_type': 'descriptive',
            'columns_needed': data_info['numeric_columns'][:3],
            'methods': ['summary_statistics'],
            'statistical_tests': [],
            'visualizations': ['summary_table'],
            'complexity': 'simple'
        }
        return defaults.get(field, None)
    
    def _create_default_plan(self, data_info: Dict[str, Any]) -> Dict[str, Any]:
        """Create a basic default plan"""
        return {
            'analysis_type': 'descriptive',
            'columns_needed': data_info['numeric_columns'][:3] + data_info['categorical_columns'][:2],
            'methods': ['summary_statistics', 'value_counts'],
            'statistical_tests': ['basic_statistics'],
            'visualizations': ['summary_table'],
            'complexity': 'simple',
            'explanation': 'Default descriptive analysis plan'
        }
    
    def _create_fallback_plan(self, query: str, df: pd.DataFrame) -> Dict[str, Any]:
        """Create a fallback plan when all else fails"""
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        return {
            'analysis_type': 'descriptive',
            'columns_needed': numeric_cols[:3] if numeric_cols else df.columns.tolist()[:3],
            'methods': ['summary_statistics'],
            'statistical_tests': [],
            'visualizations': ['summary_table'],
            'complexity': 'simple',
            'explanation': f'Fallback plan for query: {query[:50]}...'
        }
