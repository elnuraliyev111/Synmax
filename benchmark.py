#!/usr/bin/env python3
"""
Performance benchmarking for Data Agent
Tests query response times and accuracy
"""

import time
import sys
import os
from pathlib import Path
import json
from typing import List, Dict, Any

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

class PerformanceBenchmark:
    """Benchmark Data Agent performance"""
    
    def __init__(self):
        self.results = []
    
    def benchmark_queries(self, queries: List[str], df_path: str = None) -> Dict[str, Any]:
        """
        Benchmark a list of queries
        
        Args:
            queries: List of test queries
            df_path: Path to test dataset
            
        Returns:
            Benchmark results
        """
        from data_processor import DataProcessor
        from llm_interface import LLMInterface
        from analyzer import DataAnalyzer
        from query_planner import QueryPlanner
        
        # Initialize components
        openai_key = os.getenv("OPENAI_API_KEY")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        
        if not openai_key and not anthropic_key:
            raise ValueError("No API keys found for benchmarking")
        
        data_processor = DataProcessor()
        llm_interface = LLMInterface(openai_key=openai_key, anthropic_key=anthropic_key)
        analyzer = DataAnalyzer()
        query_planner = QueryPlanner(llm_interface)
        
        # Load dataset
        print("Loading dataset for benchmarking...")
        df = data_processor.load_data(df_path)
        
        if df is None:
            raise ValueError("Failed to load dataset")
        
        print(f"Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        # Benchmark each query
        benchmark_results = {
            'dataset_info': {
                'rows': df.shape[0],
                'columns': df.shape[1],
                'memory_mb': df.memory_usage(deep=True).sum() / 1024**2
            },
            'query_results': [],
            'summary': {}
        }
        
        total_time = 0
        successful_queries = 0
        
        for i, query in enumerate(queries, 1):
            print(f"\n[{i}/{len(queries)}] Benchmarking: {query}")
            
            start_time = time.time()
            
            try:
                # Time the full pipeline
                plan_start = time.time()
                plan = query_planner.plan_analysis(query, df)
                plan_time = time.time() - plan_start
                
                analysis_start = time.time()
                results = analyzer.execute_analysis(df, plan)
                analysis_time = time.time() - analysis_start
                
                response_start = time.time()
                response = llm_interface.generate_response(
                    query, plan, results, {'total_records': len(df)}
                )
                response_time = time.time() - response_start
                
                total_query_time = time.time() - start_time
                
                query_result = {
                    'query': query,
                    'success': True,
                    'times': {
                        'total': round(total_query_time, 3),
                        'planning': round(plan_time, 3),
                        'analysis': round(analysis_time, 3),
                        'response_generation': round(response_time, 3)
                    },
                    'analysis_type': plan.get('analysis_type', 'unknown'),
                    'columns_analyzed': len(plan.get('columns_needed', [])),
                    'response_length': len(response)
                }
                
                successful_queries += 1
                total_time += total_query_time
                
                print(f"  ✅ Completed in {total_query_time:.2f}s")
                
            except Exception as e:
                query_result = {
                    'query': query,
                    'success': False,
                    'error': str(e),
                    'times': {'total': time.time() - start_time}
                }
                print(f"  ❌ Failed: {str(e)}")
            
            benchmark_results['query_results'].append(query_result)
        
        # Calculate summary statistics
        successful_times = [r['times']['total'] for r in benchmark_results['query_results'] if r['success']]
        
        benchmark_results['summary'] = {
            'total_queries': len(queries),
            'successful_queries': successful_queries,
            'success_rate': successful_queries / len(queries) if queries else 0,
            'average_time': sum(successful_times) / len(successful_times) if successful_times else 0,
            'min_time': min(successful_times) if successful_times else 0,
            'max_time': max(successful_times) if successful_times else 0,
            'total_time': sum(successful_times)
        }
        
        return benchmark_results
    
    def save_results(self, results: Dict[str, Any], output_file: str = "benchmark_results.json"):
        """Save benchmark results to file"""
        results['timestamp'] = time.strftime('%Y-%m-%d %H:%M:%S')
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n📊 Results saved to {output_file}")
    
    def print_summary(self, results: Dict[str, Any]):
        """Print benchmark summary"""
        summary = results['summary']
        
        print("\n" + "="*60)
        print("📊 BENCHMARK SUMMARY")
        print("="*60)
        print(f"Dataset: {results['dataset_info']['rows']:,} rows × {results['dataset_info']['columns']} columns")
        print(f"Total queries: {summary['total_queries']}")
        print(f"Successful: {summary['successful_queries']} ({summary['success_rate']:.1%})")
        print(f"Average time: {summary['average_time']:.2f}s")
        print(f"Fastest query: {summary['min_time']:.2f}s")
        print(f"Slowest query: {summary['max_time']:.2f}s")
        print(f"Total time: {summary['total_time']:.2f}s")
        
        # Performance breakdown
        query_results = results['query_results']
        successful_results = [r for r in query_results if r['success']]
        
        if successful_results:
            print(f"\n📈 Performance by Analysis Type:")
            analysis_types = {}
            for result in successful_results:
                analysis_type = result['analysis_type']
                if analysis_type not in analysis_types:
                    analysis_types[analysis_type] = []
                analysis_types[analysis_type].append(result['times']['total'])
            
            for analysis_type, times in analysis_types.items():
                avg_time = sum(times) / len(times)
                print(f"  {analysis_type}: {avg_time:.2f}s avg ({len(times)} queries)")

def get_standard_test_queries() -> List[str]:
    """Get standard set of test queries"""
    return [
        # Basic descriptive queries (should be fast)
        "How many records are in the dataset?",
        "What are the column types?",
        "Show me basic statistics for numeric columns",
        
        # Correlation queries (medium complexity)
        "Are there correlations between variables?",
        "What variables are most related?",
        
        # Pattern recognition (higher complexity)
        "Can you identify clusters in the data?",
        "What patterns do you see?",
        
        # Anomaly detection
        "Find outliers in the data",
        "Are there any unusual patterns?",
        
        # Causal analysis (most complex)
        "What factors might drive the main outcome variable?",
        "Explain relationships in the data"
    ]

def main():
    """Run performance benchmark"""
    print("🚀 Data Agent Performance Benchmark")
    print("This will test query response times and accuracy")
    
    # Get test queries
    test_queries = get_standard_test_queries()
    
    # Initialize benchmark
    benchmark = PerformanceBenchmark()
    
    try:
        # Run benchmark
        results = benchmark.benchmark_queries(test_queries)
        
        # Print summary
        benchmark.print_summary(results)
        
        # Save results
        benchmark.save_results(results)
        
    except Exception as e:
        print(f"❌ Benchmark failed: {str(e)}")
        print("Make sure you have:")
        print("1. Set up API keys (OPENAI_API_KEY or ANTHROPIC_API_KEY)")
        print("2. Installed all requirements")
        print("3. Have access to a dataset")

if __name__ == "__main__":
    main()
