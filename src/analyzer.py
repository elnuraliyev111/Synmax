"""
Data Analyzer - Performs statistical analysis and machine learning operations
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
import warnings
from scipy import stats
from scipy.stats import zscore
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

class DataAnalyzer:
    """Advanced data analysis and machine learning operations"""
    
    def __init__(self):
        self.results_cache = {}
    
    def execute_analysis(self, df: pd.DataFrame, plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute analysis based on the plan
        
        Args:
            df: Dataset to analyze
            plan: Analysis plan from query planner
            
        Returns:
            Dictionary with analysis results
        """
        analysis_type = plan.get('analysis_type', 'descriptive')
        columns_needed = plan.get('columns_needed', [])
        methods = plan.get('methods', [])
        
        # Filter to available columns
        available_columns = [col for col in columns_needed if col in df.columns]
        
        if not available_columns:
            # Fall back to all numeric columns
            available_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        results = {
            'analysis_type': analysis_type,
            'columns_analyzed': available_columns,
            'dataset_shape': df.shape,
            'methods_used': methods
        }
        
        try:
            if analysis_type == 'descriptive':
                results.update(self._descriptive_analysis(df, available_columns))
            elif analysis_type == 'correlation':
                results.update(self._correlation_analysis(df, available_columns))
            elif analysis_type == 'clustering':
                results.update(self._clustering_analysis(df, available_columns))
            elif analysis_type == 'anomaly':
                results.update(self._anomaly_detection(df, available_columns))
            elif analysis_type == 'time_series':
                results.update(self._time_series_analysis(df, available_columns))
            elif analysis_type == 'causal':
                results.update(self._causal_analysis(df, available_columns))
            else:
                results.update(self._descriptive_analysis(df, available_columns))
                
        except Exception as e:
            results['error'] = f"Analysis failed: {str(e)}"
            # Fallback to basic descriptive stats
            results.update(self._basic_stats(df, available_columns))
        
        return results
    
    def _descriptive_analysis(self, df: pd.DataFrame, columns: List[str]) -> Dict[str, Any]:
        """Comprehensive descriptive statistics"""
        results = {}
        
        # Numeric columns
        numeric_cols = [col for col in columns if pd.api.types.is_numeric_dtype(df[col])]
        if numeric_cols:
            desc_stats = df[numeric_cols].describe()
            results['descriptive_statistics'] = desc_stats.to_dict()
            
            # Additional statistics
            results['skewness'] = df[numeric_cols].skew().to_dict()
            results['kurtosis'] = df[numeric_cols].kurtosis().to_dict()
            
            # Missing value analysis
            missing_stats = {}
            for col in numeric_cols:
                missing_count = df[col].isnull().sum()
                missing_pct = (missing_count / len(df)) * 100
                missing_stats[col] = {
                    'count': int(missing_count),
                    'percentage': round(missing_pct, 2)
                }
            results['missing_values'] = missing_stats
        
        # Categorical columns
        categorical_cols = [col for col in columns if df[col].dtype in ['object', 'category']]
        if categorical_cols:
            cat_summary = {}
            for col in categorical_cols[:5]:  # Limit to first 5 to avoid overwhelming output
                value_counts = df[col].value_counts().head(10)
                cat_summary[col] = {
                    'unique_count': df[col].nunique(),
                    'top_values': value_counts.to_dict(),
                    'missing_count': int(df[col].isnull().sum())
                }
            results['categorical_summary'] = cat_summary
        
        return results
    
    def _correlation_analysis(self, df: pd.DataFrame, columns: List[str]) -> Dict[str, Any]:
        """Correlation analysis between variables"""
        results = {}
        
        # Get numeric columns
        numeric_cols = [col for col in columns if pd.api.types.is_numeric_dtype(df[col])]
        
        if len(numeric_cols) < 2:
            return {'error': 'Need at least 2 numeric columns for correlation analysis'}
        
        # Remove columns with too many missing values
        clean_cols = []
        for col in numeric_cols:
            if df[col].isnull().sum() / len(df) < 0.5:  # Less than 50% missing
                clean_cols.append(col)
        
        if len(clean_cols) < 2:
            return {'error': 'Not enough clean numeric columns for correlation analysis'}
        
        # Calculate correlations
        df_clean = df[clean_cols].dropna()
        
        if len(df_clean) < 10:
            return {'error': 'Not enough data points after removing missing values'}
        
        # Pearson correlation
        pearson_corr = df_clean.corr(method='pearson')
        results['pearson_correlation'] = pearson_corr.to_dict()
        
        # Spearman correlation (rank-based, handles non-linear relationships)
        spearman_corr = df_clean.corr(method='spearman')
        results['spearman_correlation'] = spearman_corr.to_dict()
        
        # Find strong correlations
        strong_correlations = []
        for i in range(len(pearson_corr.columns)):
            for j in range(i+1, len(pearson_corr.columns)):
                col1, col2 = pearson_corr.columns[i], pearson_corr.columns[j]
                corr_val = pearson_corr.iloc[i, j]
                if abs(corr_val) > 0.5:  # Strong correlation threshold
                    strong_correlations.append({
                        'variable1': col1,
                        'variable2': col2,
                        'pearson_correlation': round(corr_val, 3),
                        'spearman_correlation': round(spearman_corr.iloc[i, j], 3),
                        'strength': 'strong' if abs(corr_val) > 0.7 else 'moderate'
                    })
        
        results['strong_correlations'] = strong_correlations
        results['sample_size'] = len(df_clean)
        
        return results
    
    def _clustering_analysis(self, df: pd.DataFrame, columns: List[str]) -> Dict[str, Any]:
        """Clustering analysis to find patterns"""
        results = {}
        
        # Get numeric columns for clustering
        numeric_cols = [col for col in columns if pd.api.types.is_numeric_dtype(df[col])]
        
        if len(numeric_cols) < 2:
            return {'error': 'Need at least 2 numeric columns for clustering'}
        
        # Prepare data
        df_clean = df[numeric_cols].dropna()
        
        if len(df_clean) < 10:
            return {'error': 'Not enough data points for clustering'}
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_clean)
        
        # K-means clustering with different k values
        silhouette_scores = {}
        kmeans_results = {}
        
        for k in range(2, min(8, len(df_clean)//3)):
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                cluster_labels = kmeans.fit_predict(X_scaled)
                
                silhouette_avg = silhouette_score(X_scaled, cluster_labels)
                silhouette_scores[k] = round(silhouette_avg, 3)
                
                # Store cluster centers and sizes
                cluster_sizes = pd.Series(cluster_labels).value_counts().sort_index()
                kmeans_results[k] = {
                    'silhouette_score': round(silhouette_avg, 3),
                    'cluster_sizes': cluster_sizes.to_dict(),
                    'inertia': round(kmeans.inertia_, 2)
                }
            except Exception:
                continue
        
        results['kmeans_analysis'] = kmeans_results
        
        # Find optimal number of clusters
        if silhouette_scores:
            optimal_k = max(silhouette_scores, key=silhouette_scores.get)
            results['optimal_clusters'] = optimal_k
            results['best_silhouette_score'] = silhouette_scores[optimal_k]
        
        # DBSCAN clustering (density-based)
        try:
            dbscan = DBSCAN(eps=0.5, min_samples=5)
            dbscan_labels = dbscan.fit_predict(X_scaled)
            
            n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
            n_noise = list(dbscan_labels).count(-1)
            
            results['dbscan_analysis'] = {
                'n_clusters': n_clusters,
                'n_noise_points': n_noise,
                'noise_percentage': round(n_noise / len(df_clean) * 100, 2)
            }
        except Exception:
            pass
        
        results['features_used'] = numeric_cols
        results['sample_size'] = len(df_clean)
        
        return results
    
    def _anomaly_detection(self, df: pd.DataFrame, columns: List[str]) -> Dict[str, Any]:
        """Detect anomalies and outliers"""
        results = {}
        
        # Get numeric columns
        numeric_cols = [col for col in columns if pd.api.types.is_numeric_dtype(df[col])]
        
        if not numeric_cols:
            return {'error': 'No numeric columns available for anomaly detection'}
        
        # Statistical outliers (Z-score method)
        statistical_outliers = {}
        for col in numeric_cols:
            clean_data = df[col].dropna()
            if len(clean_data) < 10:
                continue
                
            z_scores = np.abs(zscore(clean_data))
            outlier_indices = clean_data.index[z_scores > 3]
            
            statistical_outliers[col] = {
                'outlier_count': len(outlier_indices),
                'outlier_percentage': round(len(outlier_indices) / len(clean_data) * 100, 2),
                'outlier_values': clean_data[outlier_indices].tolist()[:10]  # Limit to 10 examples
            }
        
        results['statistical_outliers'] = statistical_outliers
        
        # IQR-based outliers
        iqr_outliers = {}
        for col in numeric_cols:
            clean_data = df[col].dropna()
            if len(clean_data) < 10:
                continue
            
            Q1 = clean_data.quantile(0.25)
            Q3 = clean_data.quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = clean_data[(clean_data < lower_bound) | (clean_data > upper_bound)]
            
            iqr_outliers[col] = {
                'outlier_count': len(outliers),
                'outlier_percentage': round(len(outliers) / len(clean_data) * 100, 2),
                'lower_bound': round(lower_bound, 2),
                'upper_bound': round(upper_bound, 2),
                'outlier_values': outliers.tolist()[:10]
            }
        
        results['iqr_outliers'] = iqr_outliers
        
        # Isolation Forest (multivariate outliers)
        try:
            df_clean = df[numeric_cols].dropna()
            if len(df_clean) >= 20:  # Need sufficient data for Isolation Forest
                isolation_forest = IsolationForest(contamination=0.1, random_state=42)
                outlier_labels = isolation_forest.fit_predict(df_clean)
                
                n_outliers = (outlier_labels == -1).sum()
                outlier_indices = df_clean.index[outlier_labels == -1]
                
                results['isolation_forest'] = {
                    'outlier_count': int(n_outliers),
                    'outlier_percentage': round(n_outliers / len(df_clean) * 100, 2),
                    'outlier_indices': outlier_indices.tolist()[:20]  # Limit examples
                }
        except Exception:
            pass
        
        return results
    
    def _time_series_analysis(self, df: pd.DataFrame, columns: List[str]) -> Dict[str, Any]:
        """Time series analysis for temporal patterns"""
        results = {}
        
        # Find date columns
        date_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
        
        if not date_cols:
            # Try to find date-like columns
            for col in df.columns:
                if any(word in col.lower() for word in ['date', 'time', 'created', 'updated']):
                    try:
                        df[col] = pd.to_datetime(df[col], errors='coerce')
                        if df[col].notna().sum() > len(df) * 0.5:  # More than 50% valid dates
                            date_cols.append(col)
                    except:
                        continue
        
        if not date_cols:
            return {'error': 'No date columns found for time series analysis'}
        
        # Get numeric columns for analysis
        numeric_cols = [col for col in columns if pd.api.types.is_numeric_dtype(df[col])]
        
        if not numeric_cols:
            return {'error': 'No numeric columns found for time series analysis'}
        
        # Analyze each date column
        for date_col in date_cols[:2]:  # Limit to first 2 date columns
            df_clean = df[[date_col] + numeric_cols].dropna()
            
            if len(df_clean) < 10:
                continue
            
            # Sort by date
            df_clean = df_clean.sort_values(date_col)
            
            # Basic time series stats
            date_range = {
                'start_date': str(df_clean[date_col].min()),
                'end_date': str(df_clean[date_col].max()),
                'total_days': (df_clean[date_col].max() - df_clean[date_col].min()).days,
                'data_points': len(df_clean)
            }
            
            # Trend analysis for each numeric column
            trends = {}
            for num_col in numeric_cols:
                # Simple linear trend
                x = np.arange(len(df_clean))
                y = df_clean[num_col].values
                
                try:
                    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
                    trends[num_col] = {
                        'slope': round(slope, 4),
                        'r_squared': round(r_value**2, 3),
                        'p_value': round(p_value, 4),
                        'trend_direction': 'increasing' if slope > 0 else 'decreasing',
                        'trend_strength': 'strong' if abs(r_value) > 0.7 else 'moderate' if abs(r_value) > 0.3 else 'weak'
                    }
                except:
                    continue
            
            results[f'time_series_{date_col}'] = {
                'date_range': date_range,
                'trends': trends
            }
        
        return results
    
    def _causal_analysis(self, df: pd.DataFrame, columns: List[str]) -> Dict[str, Any]:
        """Causal analysis and hypothesis generation"""
        results = {}
        
        # Get numeric columns for analysis
        numeric_cols = [col for col in columns if pd.api.types.is_numeric_dtype(df[col])]
        
        if len(numeric_cols) < 2:
            return {'error': 'Need at least 2 numeric columns for causal analysis'}
        
        # Start with correlation analysis as foundation
        corr_results = self._correlation_analysis(df, columns)
        
        if 'strong_correlations' in corr_results:
            causal_hypotheses = []
            
            for corr in corr_results['strong_correlations']:
                var1, var2 = corr['variable1'], corr['variable2']
                corr_val = corr['pearson_correlation']
                
                # Generate hypothesis based on variable names and correlation
                hypothesis = self._generate_causal_hypothesis(var1, var2, corr_val, df)
                causal_hypotheses.append(hypothesis)
            
            results['causal_hypotheses'] = causal_hypotheses
        
        # Partial correlation analysis (controlling for other variables)
        if len(numeric_cols) >= 3:
            partial_correlations = self._partial_correlation_analysis(df, numeric_cols)
            results['partial_correlations'] = partial_correlations
        
        # Statistical tests for independence
        independence_tests = {}
        for i, col1 in enumerate(numeric_cols):
            for col2 in numeric_cols[i+1:]:
                # Pearson correlation test
                clean_data = df[[col1, col2]].dropna()
                if len(clean_data) >= 10:
                    try:
                        corr_coef, p_value = stats.pearsonr(clean_data[col1], clean_data[col2])
                        independence_tests[f'{col1}_vs_{col2}'] = {
                            'correlation': round(corr_coef, 3),
                            'p_value': round(p_value, 4),
                            'significant': p_value < 0.05,
                            'sample_size': len(clean_data)
                        }
                    except:
                        continue
        
        results['independence_tests'] = independence_tests
        
        # Confounding variable analysis
        confounders = self._identify_potential_confounders(df, numeric_cols)
        results['potential_confounders'] = confounders
        
        return results
    
    def _generate_causal_hypothesis(self, var1: str, var2: str, correlation: float, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate plausible causal hypothesis based on variable names and correlation"""
        
        # Common causal indicators in variable names
        outcome_indicators = ['sales', 'revenue', 'profit', 'growth', 'success', 'performance', 'score', 'rating']
        driver_indicators = ['price', 'cost', 'investment', 'marketing', 'advertising', 'experience', 'age', 'size']
        
        var1_lower = var1.lower()
        var2_lower = var2.lower()
        
        # Determine likely direction
        var1_is_outcome = any(indicator in var1_lower for indicator in outcome_indicators)
        var2_is_outcome = any(indicator in var2_lower for indicator in outcome_indicators)
        var1_is_driver = any(indicator in var1_lower for indicator in driver_indicators)
        var2_is_driver = any(indicator in var2_lower for indicator in driver_indicators)
        
        if var1_is_driver and var2_is_outcome:
            likely_cause, likely_effect = var1, var2
        elif var2_is_driver and var1_is_outcome:
            likely_cause, likely_effect = var2, var1
        else:
            # Default to alphabetical order if unclear
            likely_cause, likely_effect = sorted([var1, var2])[0], sorted([var1, var2])[1]
        
        # Generate hypothesis text
        if correlation > 0:
            direction = "positively"
            explanation = f"increases in {likely_cause} are associated with increases in {likely_effect}"
        else:
            direction = "negatively"
            explanation = f"increases in {likely_cause} are associated with decreases in {likely_effect}"
        
        # Strength assessment
        strength = abs(correlation)
        if strength > 0.7:
            strength_desc = "strong"
        elif strength > 0.5:
            strength_desc = "moderate"
        else:
            strength_desc = "weak"
        
        return {
            'hypothesis': f"{likely_cause} may {direction} influence {likely_effect}",
            'explanation': explanation,
            'correlation_strength': strength_desc,
            'correlation_value': correlation,
            'likely_cause': likely_cause,
            'likely_effect': likely_effect,
            'caveats': [
                "Correlation does not prove causation",
                "Other unmeasured variables may explain this relationship",
                "The direction of causality could be reversed",
                "This is a statistical observation, not a proven causal relationship"
            ]
        }
    
    def _partial_correlation_analysis(self, df: pd.DataFrame, numeric_cols: List[str]) -> Dict[str, Any]:
        """Analyze partial correlations controlling for other variables"""
        results = {}
        
        try:
            from scipy.stats import pearsonr
            
            # For each pair of variables, calculate correlation controlling for others
            for i, var1 in enumerate(numeric_cols):
                for var2 in numeric_cols[i+1:]:
                    control_vars = [col for col in numeric_cols if col not in [var1, var2]]
                    
                    if len(control_vars) == 0:
                        continue
                    
                    # Get clean data
                    all_vars = [var1, var2] + control_vars
                    clean_data = df[all_vars].dropna()
                    
                    if len(clean_data) < 20:
                        continue
                    
                    # Simple partial correlation (residuals method)
                    try:
                        # Regress var1 on control variables
                        from sklearn.linear_model import LinearRegression
                        
                        reg1 = LinearRegression()
                        reg1.fit(clean_data[control_vars], clean_data[var1])
                        residuals1 = clean_data[var1] - reg1.predict(clean_data[control_vars])
                        
                        # Regress var2 on control variables
                        reg2 = LinearRegression()
                        reg2.fit(clean_data[control_vars], clean_data[var2])
                        residuals2 = clean_data[var2] - reg2.predict(clean_data[control_vars])
                        
                        # Correlation of residuals
                        partial_corr, p_value = pearsonr(residuals1, residuals2)
                        
                        results[f'{var1}_vs_{var2}'] = {
                            'partial_correlation': round(partial_corr, 3),
                            'p_value': round(p_value, 4),
                            'controlled_for': control_vars,
                            'sample_size': len(clean_data)
                        }
                    except:
                        continue
            
        except ImportError:
            results['error'] = 'Advanced statistical libraries not available'
        
        return results
    
    def _identify_potential_confounders(self, df: pd.DataFrame, numeric_cols: List[str]) -> List[Dict[str, Any]]:
        """Identify variables that might be confounding relationships"""
        confounders = []
        
        # Look for variables correlated with multiple other variables
        if len(numeric_cols) < 3:
            return confounders
        
        try:
            corr_matrix = df[numeric_cols].corr()
            
            for col in numeric_cols:
                # Count strong correlations with other variables
                strong_corrs = (abs(corr_matrix[col]) > 0.5).sum() - 1  # Exclude self-correlation
                
                if strong_corrs >= 2:  # Correlated with at least 2 other variables
                    correlated_vars = corr_matrix[col][abs(corr_matrix[col]) > 0.5].index.tolist()
                    correlated_vars.remove(col)  # Remove self
                    
                    confounders.append({
                        'variable': col,
                        'correlated_with': correlated_vars,
                        'n_strong_correlations': strong_corrs,
                        'max_correlation': round(abs(corr_matrix[col]).drop(col).max(), 3)
                    })
        except:
            pass
        
        return confounders
    
    def _basic_stats(self, df: pd.DataFrame, columns: List[str]) -> Dict[str, Any]:
        """Fallback method for basic statistics"""
        numeric_cols = [col for col in columns if pd.api.types.is_numeric_dtype(df[col])]
        
        if not numeric_cols:
            return {'error': 'No numeric columns available for analysis'}
        
        return {
            'basic_statistics': df[numeric_cols].describe().to_dict(),
            'sample_size': len(df),
            'columns_analyzed': numeric_cols
        }
