# Data Agent - Advanced Dataset Analysis Assistant

A powerful CLI-based data analysis agent that uses LLMs to answer natural language questions about datasets. The agent can perform everything from simple data retrieval to advanced analytics including pattern recognition, anomaly detection, and causal hypothesis generation.

## Features

🔍 **Natural Language Queries**: Ask questions in plain English about your data
📊 **Advanced Analytics**: Pattern recognition, clustering, correlations, and trend analysis
🚨 **Anomaly Detection**: Identify outliers and rule violations
🧠 **Causal Analysis**: Generate plausible hypotheses with supporting evidence
⚡ **Fast Performance**: Optimized for speed and accuracy
🔧 **Flexible Input**: Support for local files or automatic dataset download

## Installation & Quick Start

### Prerequisites
- Python 3.10 or higher
- OpenAI API key OR Anthropic API key

### Setup

1. **Clone the repository**:
```bash
git clone <your-repo-url>
cd Synmax
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**:
Create a `.env` file in the project root or set environment variables:
```bash
# For OpenAI (recommended for best performance)
OPENAI_API_KEY=your_openai_api_key_here

# OR for Anthropic
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

4. **Run the agent**:
```bash
python main.py
```

## Dataset Setup

The agent supports two methods for dataset access:

### Method 1: Local File Path
When prompted, provide the full path to your dataset file:
```
Enter dataset path: /path/to/your/dataset.csv
```

### Method 2: Automatic Download
The agent can automatically download the target dataset from Google Drive. Simply press Enter when prompted for a path, and it will:
- Download the dataset to `./data/` directory
- Cache it for future use
- Handle the download automatically

**Note**: The dataset file is excluded from version control via `.gitignore`.

## Usage Examples

### Basic Queries
```
> How many records are in the dataset?
> What are the column names and their data types?
> Show me summary statistics for all numeric columns
```

### Pattern Recognition
```
> Are there any correlations between variables?
> Can you identify clusters in the data?
> What trends do you see over time?
```

### Anomaly Detection
```
> Find outliers in the numerical columns
> Are there any unusual patterns in the data?
> Detect records that violate expected business rules
```

### Advanced Analysis
```
> What factors might be causing the increase in sales?
> Explain the relationship between customer age and purchase amount
> What are the key drivers of customer churn?
```

## Sample Output

### Query: "Find correlations between numerical variables"
```
Analysis: Correlation Analysis
Method: Pearson correlation coefficient
Columns analyzed: ['price', 'quantity', 'revenue', 'customer_age']

Key Findings:
• Strong positive correlation (0.89) between quantity and revenue
• Moderate correlation (0.67) between customer_age and price
• Weak negative correlation (-0.23) between price and quantity

Evidence:
- Correlation matrix computed using pandas.corr()
- Statistical significance tested (p < 0.05 for all strong correlations)
- Sample size: 10,000 records

Limitations:
- Correlation does not imply causation
- Linear relationships only (Pearson)
- Outliers may influence results
```

### Query: "Detect anomalies in the sales data"
```
Analysis: Anomaly Detection
Method: Isolation Forest + Statistical outliers (Z-score > 3)

Anomalies Found: 45 records (0.45% of data)

Key Findings:
• 23 records with unusually high transaction amounts (>$10,000)
• 15 records with impossible dates (future dates)
• 7 records with negative quantities

Evidence:
- Isolation Forest contamination rate: 0.01
- Z-score threshold: 3 standard deviations
- Manual validation of extreme values

Recommendations:
- Review data collection process for date validation
- Investigate high-value transactions for legitimacy
- Implement quantity validation rules
```

## Technical Architecture

### Core Components

1. **Data Ingestion** (`src/data_processor.py`)
   - Automatic schema inference
   - Type detection and conversion
   - Missing value handling strategies
   - Data validation and cleaning

2. **LLM Integration** (`src/llm_interface.py`)
   - OpenAI GPT-4 and Anthropic Claude support
   - Prompt engineering for data analysis
   - Response parsing and validation

3. **Analysis Engine** (`src/analyzer.py`)
   - Statistical analysis functions
   - Machine learning algorithms
   - Visualization generation
   - Pattern recognition methods

4. **Query Planning** (`src/query_planner.py`)
   - Natural language understanding
   - Analysis strategy selection
   - Multi-step query decomposition

### Analysis Capabilities

- **Descriptive Statistics**: Mean, median, mode, distributions
- **Correlation Analysis**: Pearson, Spearman, Kendall correlations
- **Clustering**: K-means, DBSCAN, Hierarchical clustering
- **Anomaly Detection**: Isolation Forest, Statistical outliers, Local Outlier Factor
- **Time Series**: Trend analysis, seasonality detection, forecasting
- **Causal Analysis**: Statistical tests, confounding variable detection

## Assumptions & Limitations

### Assumptions
- Dataset fits in memory (for datasets >1GB, consider chunking)
- Data is primarily tabular (CSV, Excel, JSON formats)
- English language queries only
- Numerical analysis assumes continuous variables where appropriate

### Limitations
- **Causal Inference**: Correlation ≠ causation; hypotheses require domain expertise validation
- **Sample Size**: Very small datasets (<100 rows) may produce unreliable statistical results
- **Data Quality**: Garbage in, garbage out - results depend on data quality
- **Complex Relationships**: May miss non-linear or highly complex relationships
- **Real-time Data**: Designed for static datasets, not streaming data

### Performance Notes
- Query response time: 2-15 seconds depending on complexity
- Memory usage scales with dataset size
- LLM API calls add latency but improve accuracy

## Contributing

This project was developed as part of a technical assessment. The codebase is designed to be:
- Modular and extensible
- Well-documented
- Production-ready with proper error handling
- Optimized for both accuracy and speed

## License

This project is developed for evaluation purposes. Please ensure you have appropriate API keys and follow the terms of service for OpenAI/Anthropic APIs.
