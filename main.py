#!/usr/bin/env python3
"""
Data Agent - Advanced Dataset Analysis Assistant
Main entry point for the CLI application
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data_processor import DataProcessor
from llm_interface import LLMInterface
from analyzer import DataAnalyzer
from query_planner import QueryPlanner

console = Console()

def print_welcome():
    """Print welcome message and instructions"""
    welcome_text = Text()
    welcome_text.append("🤖 Data Agent - Advanced Analytics Assistant\n\n", style="bold blue")
    welcome_text.append("I can help you analyze your dataset with natural language queries!\n\n", style="white")
    welcome_text.append("Examples:\n", style="bold white")
    welcome_text.append("• 'Show me correlations between variables'\n", style="cyan")
    welcome_text.append("• 'Find outliers in the data'\n", style="cyan")
    welcome_text.append("• 'What patterns do you see in sales over time?'\n", style="cyan")
    welcome_text.append("• 'Explain the relationship between age and income'\n\n", style="cyan")
    welcome_text.append("Type 'quit' or 'exit' to end the session.", style="yellow")
    
    console.print(Panel(welcome_text, title="Welcome", border_style="blue"))

def setup_environment():
    """Load environment variables and validate API keys"""
    load_dotenv()
    
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    
    if not openai_key and not anthropic_key:
        console.print("[red]Error: No API keys found![/red]")
        console.print("Please set either OPENAI_API_KEY or ANTHROPIC_API_KEY in your environment or .env file")
        sys.exit(1)
    
    return openai_key, anthropic_key

def get_dataset_path():
    """Get dataset path from user or use auto-download"""
    console.print("\n[bold]Dataset Setup[/bold]")
    console.print("Options:")
    console.print("1. Press Enter to auto-download the target dataset")
    console.print("2. Enter path to your local dataset file")
    
    path = input("\nEnter dataset path (or press Enter for auto-download): ").strip()
    
    if not path:
        # Auto-download option
        console.print("[yellow]Auto-downloading dataset...[/yellow]")
        return None
    else:
        if not os.path.exists(path):
            console.print(f"[red]Error: File not found: {path}[/red]")
            return get_dataset_path()
        return path

def main():
    """Main application loop"""
    try:
        # Setup
        console.clear()
        print_welcome()
        
        # Environment setup
        openai_key, anthropic_key = setup_environment()
        
        # Get dataset
        dataset_path = get_dataset_path()
        
        # Initialize components
        console.print("\n[yellow]Initializing components...[/yellow]")
        
        data_processor = DataProcessor()
        llm_interface = LLMInterface(openai_key=openai_key, anthropic_key=anthropic_key)
        analyzer = DataAnalyzer()
        query_planner = QueryPlanner(llm_interface)
        
        # Load and process data
        console.print("[yellow]Loading dataset...[/yellow]")
        df = data_processor.load_data(dataset_path)
        
        if df is None:
            console.print("[red]Failed to load dataset. Exiting.[/red]")
            sys.exit(1)
        
        console.print(f"[green]✓ Dataset loaded successfully![/green]")
        console.print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        # Data overview
        overview = data_processor.get_data_overview(df)
        console.print(f"\n[bold]Data Overview:[/bold]")
        console.print(overview)
        
        # Main interaction loop
        console.print(f"\n[bold green]🚀 Ready for your questions![/bold green]")
        console.print("Type your question below:")
        
        while True:
            try:
                query = input(f"\n> ").strip()
                
                if not query:
                    continue
                    
                if query.lower() in ['quit', 'exit', 'q']:
                    console.print("[yellow]Thank you for using Data Agent! 👋[/yellow]")
                    break
                
                # Special commands that don't need LLM
                if query.lower() in ['explore', 'columns', 'info', 'structure']:
                    console.print(f"[bold blue]📊 Dataset Structure:[/bold blue]")
                    console.print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
                    console.print(f"\nColumns:")
                    for i, col in enumerate(df.columns, 1):
                        col_type = str(df[col].dtype)
                        non_null = df[col].count()
                        console.print(f"  {i:2d}. {col:<30} ({col_type:<10}) - {non_null:,} non-null")
                    
                    console.print(f"\nSample data (first 3 rows):")
                    console.print(df.head(3).to_string())
                    continue
                
                # Process query
                console.print(f"[yellow]🤔 Analyzing your query...[/yellow]")
                
                # Plan the analysis
                plan = query_planner.plan_analysis(query, df)
                
                if not plan:
                    console.print("[red]I couldn't understand your query. Please try rephrasing it.[/red]")
                    continue
                
                # Execute analysis
                console.print(f"[yellow]📊 Executing analysis...[/yellow]")
                results = analyzer.execute_analysis(df, plan)
                
                # Generate response
                console.print(f"[yellow]🎯 Generating insights...[/yellow]")
                try:
                    response = llm_interface.generate_response(query, plan, results, {'total_records': len(df)})
                except Exception as e:
                    # If LLM fails, show raw results
                    console.print(f"[yellow]⚠️ LLM unavailable, showing raw analysis results:[/yellow]")
                    response = f"Analysis completed successfully!\n\nQuery: {query}\nAnalysis Type: {plan.get('analysis_type', 'unknown')}\nColumns Analyzed: {', '.join(plan.get('columns_needed', []))}\n\nRaw Results:\n{str(results)[:1000]}..."
                
                # Display results
                console.print(f"\n[bold blue]Analysis Results:[/bold blue]")
                console.print(Panel(response, border_style="blue"))
                
            except KeyboardInterrupt:
                console.print(f"\n[yellow]Analysis interrupted. Type 'quit' to exit.[/yellow]")
                continue
            except Exception as e:
                console.print(f"[red]Error processing query: {str(e)}[/red]")
                console.print("[yellow]Please try a different question.[/yellow]")
                continue
                
    except KeyboardInterrupt:
        console.print(f"\n[yellow]Goodbye! 👋[/yellow]")
    except Exception as e:
        console.print(f"[red]Fatal error: {str(e)}[/red]")
        sys.exit(1)

if __name__ == "__main__":
    main()
