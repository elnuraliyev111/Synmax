#!/usr/bin/env python3
"""
Example usage of the Data Agent for automated testing
This script demonstrates various types of queries the agent can handle
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data_processor import DataProcessor
from llm_interface import LLMInterface
from analyzer import DataAnalyzer
from query_planner import QueryPlanner

def test_queries():
    """Test various query types"""
    
    # Sample queries to test
    test_queries = [
        # Descriptive queries
        "How many records are in the dataset?",
        "What are the basic statistics for all numeric columns?",
        "Show me the data types and missing values",
        
        # Correlation queries
        "Are there any strong correlations between variables?",
        "What variables are most related to sales?",
        "Find relationships between price and quantity",
        
        # Pattern recognition
        "Can you identify clusters in the data?",
        "What patterns do you see in customer behavior?",
        "Group similar records together",
        
        # Anomaly detection
        "Find outliers in the dataset",
        "Are there any unusual patterns?",
        "Detect anomalies in the sales data",
        
        # Time series (if applicable)
        "What trends do you see over time?",
        "How has performance changed over the years?",
        "Are there seasonal patterns?",
        
        # Causal analysis
        "What factors might influence customer satisfaction?",
        "Explain the relationship between marketing spend and revenue",
        "What drives high performance in this dataset?"
    ]
    
    return test_queries

def run_example_analysis():
    """Run example analysis with sample queries"""
    
    print("🧪 Data Agent Example Analysis")
    print("=" * 50)
    
    try:
        # Initialize components (you'll need to set up API keys)
        openai_key = os.getenv("OPENAI_API_KEY")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        
        if not openai_key and not anthropic_key:
            print("❌ No API keys found!")
            print("Please set OPENAI_API_KEY or ANTHROPIC_API_KEY in your environment")
            return
        
        data_processor = DataProcessor()
        llm_interface = LLMInterface(openai_key=openai_key, anthropic_key=anthropic_key)
        analyzer = DataAnalyzer()
        query_planner = QueryPlanner(llm_interface)
        
        # Load sample dataset (you can replace this with your own)
        print("📊 Loading dataset...")
        df = data_processor.load_data()  # Will auto-download if no path provided
        
        if df is None:
            print("❌ Failed to load dataset")
            return
        
        print(f"✅ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        # Test a few sample queries
        sample_queries = [
            "How many records are in the dataset?",
            "What are the basic statistics for numeric columns?",
            "Are there any correlations between variables?"
        ]
        
        for i, query in enumerate(sample_queries, 1):
            print(f"\n🔍 Query {i}: {query}")
            print("-" * 40)
            
            try:
                # Plan analysis
                plan = query_planner.plan_analysis(query, df)
                print(f"📋 Analysis type: {plan.get('analysis_type', 'unknown')}")
                
                # Execute analysis
                results = analyzer.execute_analysis(df, plan)
                print(f"📊 Analysis completed: {len(results)} result items")
                
                # Generate response
                response = llm_interface.generate_response(query, plan, results, {'total_records': len(df)})
                print(f"💡 Response preview: {response[:200]}...")
                
            except Exception as e:
                print(f"❌ Error processing query: {str(e)}")
        
        print("\n🎉 Example analysis completed!")
        print("Run 'python main.py' for interactive mode")
        
    except Exception as e:
        print(f"❌ Example failed: {str(e)}")

if __name__ == "__main__":
    run_example_analysis()
