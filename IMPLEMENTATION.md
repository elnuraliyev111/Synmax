# Implementation Notes & Technical Details

## Architecture Overview

The Data Agent is built with a modular architecture consisting of four core components:

### 1. Data Processor (`src/data_processor.py`)
- **Purpose**: Handles data ingestion, cleaning, and preprocessing
- **Key Features**:
  - Automatic dataset download from Google Drive
  - Robust CSV parsing with multiple encoding/separator attempts
  - Intelligent type inference (numeric, datetime, categorical)
  - Missing value handling and data validation
  - Memory-efficient processing for large datasets

### 2. LLM Interface (`src/llm_interface.py`)
- **Purpose**: Manages communication with OpenAI and Anthropic APIs
- **Key Features**:
  - Dual LLM support (OpenAI GPT-4o-mini, Anthropic Claude-3-Haiku)
  - Query planning through structured prompts
  - Result interpretation and response generation
  - Fallback mechanisms for API failures
  - Optimized for both speed and accuracy

### 3. Data Analyzer (`src/analyzer.py`)
- **Purpose**: Performs statistical analysis and machine learning operations
- **Key Features**:
  - **Descriptive Analytics**: Summary statistics, distributions, missing value analysis
  - **Correlation Analysis**: Pearson, Spearman correlations with significance testing
  - **Clustering**: K-means, DBSCAN with silhouette analysis
  - **Anomaly Detection**: Isolation Forest, statistical outliers, IQR method
  - **Time Series**: Trend analysis, seasonality detection
  - **Causal Analysis**: Partial correlations, independence tests, hypothesis generation

### 4. Query Planner (`src/query_planner.py`)
- **Purpose**: Translates natural language queries into analysis plans
- **Key Features**:
  - Pattern matching for common query types
  - LLM-powered planning for complex queries
  - Column extraction from natural language
  - Plan validation and enhancement
  - Fallback mechanisms for robust operation

## Advanced Features

### Intelligent Type Inference
```python
# Automatically detects and converts:
# - Numeric strings with currency symbols ($1,234.56)
# - Date strings in various formats
# - Categorical variables with low cardinality
# - Missing value indicators ('null', 'None', '', etc.)
```

### Multi-Method Anomaly Detection
- **Statistical Outliers**: Z-score > 3 standard deviations
- **IQR Method**: Values beyond Q1-1.5*IQR or Q3+1.5*IQR
- **Isolation Forest**: Multivariate outlier detection
- **Business Rule Validation**: Domain-specific anomaly detection

### Causal Hypothesis Generation
- Variable name analysis for likely cause/effect relationships
- Partial correlation analysis controlling for confounders
- Statistical significance testing
- Explicit caveats about correlation vs. causation

### Performance Optimizations
- **Lazy Loading**: Process only necessary columns
- **Chunking**: Handle large datasets in memory-efficient chunks
- **Caching**: Store intermediate results for repeated queries
- **Early Termination**: Stop processing for obviously impossible queries

## Security & Best Practices

### API Key Management
```python
# Environment variable approach (recommended)
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here

# .env file support for local development
# Keys never stored in code or version control
```

### Data Privacy
- No data uploaded to external services (except LLM API calls for planning)
- Dataset files excluded from version control (`.gitignore`)
- Local processing only - no cloud storage dependencies
- API calls contain only metadata, not raw data

### Error Handling
- Graceful degradation when LLM APIs are unavailable
- Fallback analysis methods for each query type
- Comprehensive input validation
- User-friendly error messages with actionable suggestions

## Evaluation Metrics

### Accuracy (70% weight)
- **Correctness**: Numerical accuracy of statistical calculations
- **Methodology**: Appropriate method selection for query type
- **Evidence**: Supporting data and confidence intervals
- **Limitations**: Explicit discussion of analysis limitations

### Speed (30% weight)
- **Response Time**: End-to-end query processing time
- **Scalability**: Performance with larger datasets
- **Efficiency**: Memory usage and computational complexity

### Bonus Features
- **Insight Quality**: Non-obvious patterns and business implications
- **Data Quality Issues**: Detection of problematic data that affects conclusions
- **Robustness Checks**: Validation of findings with alternative methods

## Configuration Options

### Performance Tuning
```python
# config.py settings
MAX_COLUMNS_FOR_ANALYSIS = 20    # Limit for performance
MAX_CORRELATION_PAIRS = 50       # Prevent overwhelming output
CHUNK_SIZE = 10000              # For large dataset processing
MAX_MEMORY_MB = 1000            # Memory usage limit
```

### LLM Settings
```python
# Model selection for speed vs. capability tradeoff
OPENAI_MODEL = "gpt-4o-mini"     # Fast and cost-effective
ANTHROPIC_MODEL = "claude-3-haiku-20240307"  # Good balance
TEMPERATURE = 0.1                # Low for consistent, factual responses
```

## Testing Strategy

### Unit Tests (`tests/test_agent.py`)
- Component isolation testing
- Mock LLM responses for consistent testing
- Edge case handling validation
- Performance regression detection

### Integration Tests (`examples/example_usage.py`)
- End-to-end workflow validation
- API integration testing
- Real dataset compatibility
- Error recovery testing

### Performance Benchmarks (`benchmark.py`)
- Query response time measurement
- Accuracy validation against known results
- Scalability testing with different dataset sizes
- Resource usage monitoring

## Deployment Considerations

### Dependencies
- **Core**: pandas, numpy, scikit-learn, scipy
- **LLM**: openai, anthropic
- **Utilities**: rich (CLI formatting), python-dotenv
- **Optional**: plotly (enhanced visualizations)

### System Requirements
- **Python**: 3.10+ (for modern type hints and performance)
- **Memory**: 2GB+ recommended for medium datasets
- **Storage**: 1GB+ for dataset caching and dependencies

### Environment Setup
```bash
# 1. Clone repository
git clone <repo-url>
cd Synmax

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API keys
cp .env.example .env
# Edit .env with your API keys

# 4. Run setup
python setup.py

# 5. Start analysis
python main.py
```

## Extension Points

### Adding New Analysis Types
1. Extend `analyzer.py` with new analysis methods
2. Update `query_planner.py` patterns and method mappings
3. Add corresponding LLM prompts in `llm_interface.py`
4. Update test coverage

### Custom Data Sources
1. Extend `data_processor.py` with new loaders
2. Add format-specific preprocessing logic
3. Update schema inference for new data types

### Additional LLM Providers
1. Add provider-specific client in `llm_interface.py`
2. Implement provider-specific prompt formatting
3. Add configuration options in `config.py`

This implementation balances accuracy, speed, and maintainability while providing a solid foundation for advanced data analysis through natural language queries.
