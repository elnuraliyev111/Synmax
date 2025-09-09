"""
LLM Interface - Handles communication with OpenAI and Anthropic APIs
"""

import os
from typing import Optional, Dict, Any, List
import json
import pandas as pd
from datetime import datetime

# Try importing both LLM libraries
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

class LLMInterface:
    """Interface for LLM services (OpenAI and Anthropic)"""
    
    def __init__(self, openai_key: Optional[str] = None, anthropic_key: Optional[str] = None):
        self.openai_client = None
        self.anthropic_client = None
        
        # Initialize OpenAI
        if openai_key and OPENAI_AVAILABLE:
            self.openai_client = openai.OpenAI(api_key=openai_key)
            self.primary_provider = "openai"
        
        # Initialize Anthropic
        if anthropic_key and ANTHROPIC_AVAILABLE:
            self.anthropic_client = anthropic.Anthropic(api_key=anthropic_key)
            if not self.openai_client:  # Use Anthropic as primary if OpenAI not available
                self.primary_provider = "anthropic"
        
        if not self.openai_client and not self.anthropic_client:
            raise ValueError("No valid API keys or libraries available")
    
    def plan_query(self, user_query: str, data_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Plan analysis strategy based on user query and data characteristics
        
        Args:
            user_query: Natural language query from user
            data_info: Information about the dataset
            
        Returns:
            Dictionary with analysis plan
        """
        system_prompt = """You are a data analysis expert. Given a user's natural language query and dataset information, 
create a detailed analysis plan. Return your response as a JSON object with the following structure:

{
    "analysis_type": "descriptive|correlation|clustering|anomaly|time_series|causal",
    "columns_needed": ["col1", "col2"],
    "methods": ["method1", "method2"],
    "statistical_tests": ["test1", "test2"],
    "visualizations": ["viz1", "viz2"],
    "complexity": "simple|medium|complex",
    "explanation": "Brief explanation of the approach"
}

Analysis types:
- descriptive: Basic statistics, summaries, counts
- correlation: Relationships between variables
- clustering: Pattern recognition, grouping
- anomaly: Outlier detection, unusual patterns
- time_series: Trends over time, seasonality
- causal: Investigating cause-effect relationships

Be specific about which columns to analyze and which methods to use."""

        user_prompt = f"""
Dataset Information:
- Shape: {data_info.get('shape', 'Unknown')}
- Columns: {', '.join(data_info.get('columns', []))}
- Numeric columns: {', '.join(data_info.get('numeric_columns', []))}
- Categorical columns: {', '.join(data_info.get('categorical_columns', []))}
- Date columns: {', '.join(data_info.get('date_columns', []))}

User Query: "{user_query}"

Create an analysis plan to answer this query.
"""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=1000)
            
            # Try to parse JSON response
            try:
                plan = json.loads(response)
                return plan
            except json.JSONDecodeError:
                # Fallback: extract key information with regex/text parsing
                return self._parse_plan_fallback(response, user_query, data_info)
                
        except Exception as e:
            print(f"Error planning query: {str(e)}")
            return self._create_default_plan(user_query, data_info)
    
    def generate_response(self, user_query: str, analysis_plan: Dict[str, Any], 
                         results: Dict[str, Any], df_info: Dict[str, Any]) -> str:
        """
        Generate comprehensive response based on analysis results
        
        Args:
            user_query: Original user query
            analysis_plan: The analysis plan that was executed
            results: Results from the analysis
            df_info: Basic dataframe information
            
        Returns:
            Formatted response string
        """
        system_prompt = """You are a senior data analyst providing insights. Given analysis results, 
create a comprehensive, professional response that includes:

1. Direct answer to the user's question
2. Key findings with specific numbers/evidence
3. Methods used and their reliability
4. Limitations and caveats
5. Actionable insights or recommendations

Use clear, concise language. Be precise with numbers and statistical terms.
When discussing correlations, emphasize that correlation ≠ causation.
Always mention sample sizes and confidence levels when relevant.
For anomalies, provide context about why they might be unusual.
For patterns, explain their potential business significance."""

        user_prompt = f"""
Original Query: "{user_query}"

Analysis Plan Executed:
- Type: {analysis_plan.get('analysis_type', 'unknown')}
- Methods: {', '.join(analysis_plan.get('methods', []))}
- Columns analyzed: {', '.join(analysis_plan.get('columns_needed', []))}

Dataset Context:
- Total records: {df_info.get('total_records', 'unknown')}
- Columns analyzed: {len(analysis_plan.get('columns_needed', []))}

Analysis Results:
{self._format_results_for_llm(results)}

Please provide a comprehensive analysis response.
"""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=2000)
            return response
        except Exception as e:
            return f"Analysis completed, but there was an error generating the response: {str(e)}\n\nRaw results: {results}"
    
    def _call_llm(self, system_prompt: str, user_prompt: str, max_tokens: int = 1500) -> str:
        """Call the available LLM service"""
        try:
            if self.primary_provider == "openai" and self.openai_client:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4o-mini",  # Using the newer, faster model
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    max_tokens=max_tokens,
                    temperature=0.1
                )
                return response.choices[0].message.content
            
            elif self.primary_provider == "anthropic" and self.anthropic_client:
                response = self.anthropic_client.messages.create(
                    model="claude-3-haiku-20240307",  # Fast and capable model
                    max_tokens=max_tokens,
                    temperature=0.1,
                    system=system_prompt,
                    messages=[
                        {"role": "user", "content": user_prompt}
                    ]
                )
                return response.content[0].text
            
            else:
                raise ValueError("No LLM client available")
                
        except Exception as e:
            raise Exception(f"LLM API call failed: {str(e)}")
    
    def _format_results_for_llm(self, results: Dict[str, Any]) -> str:
        """Format analysis results for LLM consumption"""
        formatted = []
        
        for key, value in results.items():
            if isinstance(value, dict):
                formatted.append(f"\n{key.title()}:")
                for sub_key, sub_value in value.items():
                    formatted.append(f"  - {sub_key}: {sub_value}")
            elif isinstance(value, list):
                formatted.append(f"\n{key.title()}: {', '.join(map(str, value))}")
            elif isinstance(value, (int, float)):
                formatted.append(f"\n{key.title()}: {value}")
            else:
                formatted.append(f"\n{key.title()}: {str(value)[:200]}")  # Truncate long strings
        
        return '\n'.join(formatted)
    
    def _parse_plan_fallback(self, response: str, user_query: str, data_info: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback method to parse analysis plan from text response"""
        # Simple keyword-based analysis type detection
        query_lower = user_query.lower()
        
        if any(word in query_lower for word in ['correlat', 'relationship', 'connect', 'associate']):
            analysis_type = "correlation"
        elif any(word in query_lower for word in ['cluster', 'group', 'segment', 'pattern']):
            analysis_type = "clustering"
        elif any(word in query_lower for word in ['outlier', 'anomal', 'unusual', 'strange']):
            analysis_type = "anomaly"
        elif any(word in query_lower for word in ['trend', 'time', 'over time', 'temporal']):
            analysis_type = "time_series"
        elif any(word in query_lower for word in ['cause', 'effect', 'impact', 'influence']):
            analysis_type = "causal"
        else:
            analysis_type = "descriptive"
        
        return {
            "analysis_type": analysis_type,
            "columns_needed": data_info.get('numeric_columns', [])[:5],  # Limit to first 5
            "methods": self._get_default_methods(analysis_type),
            "statistical_tests": [],
            "visualizations": ["correlation_matrix", "distribution_plots"],
            "complexity": "medium",
            "explanation": f"Automated plan for {analysis_type} analysis"
        }
    
    def _get_default_methods(self, analysis_type: str) -> List[str]:
        """Get default methods for each analysis type"""
        method_map = {
            "descriptive": ["summary_statistics", "value_counts"],
            "correlation": ["pearson_correlation", "spearman_correlation"],
            "clustering": ["kmeans", "dbscan"],
            "anomaly": ["isolation_forest", "statistical_outliers"],
            "time_series": ["trend_analysis", "seasonality_detection"],
            "causal": ["correlation_analysis", "statistical_tests"]
        }
        return method_map.get(analysis_type, ["summary_statistics"])
    
    def _create_default_plan(self, user_query: str, data_info: Dict[str, Any]) -> Dict[str, Any]:
        """Create a basic default analysis plan"""
        return {
            "analysis_type": "descriptive",
            "columns_needed": data_info.get('numeric_columns', [])[:3],
            "methods": ["summary_statistics", "correlation_analysis"],
            "statistical_tests": [],
            "visualizations": ["summary_table"],
            "complexity": "simple",
            "explanation": "Default analysis plan - basic descriptive statistics"
        }
