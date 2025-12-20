# Databricks notebook source
# MAGIC %md
# MAGIC # Automatic DQX Quality Check Generator
# MAGIC
# MAGIC This notebook provides a function that automatically generates YAML quality checks based on your DataFrame schema and custom rules.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Install DQX

# COMMAND ----------

# MAGIC %pip install databricks-labs-dqx
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Import Required Libraries

# COMMAND ----------

import yaml
from pyspark.sql import DataFrame
from pyspark.sql.types import StringType, IntegerType, LongType, DateType, TimestampType, DoubleType, FloatType, DecimalType
from typing import List, Dict, Optional
import re
from databricks.labs.dqx.engine import DQEngine
from databricks.sdk import WorkspaceClient
from databricks.labs.dqx.metrics_observer import DQMetricsObserver

# COMMAND ----------

# Create workspace client and metrics observer
ws = WorkspaceClient()
observer = DQMetricsObserver(name="test_run")
dq_engine = DQEngine(ws, observer=observer)

print("✓ DQX Engine initialized!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Auto-Check Generator Function

# COMMAND ----------

def generate_quality_checks(
    df: DataFrame,
    date_columns: Optional[List[str]] = None,
    timestamp_columns: Optional[List[str]] = None,
    non_negative_columns: Optional[List[str]] = None,
    non_positive_columns: Optional[List[str]] = None,
    sample_size: int = 10,
    return_yaml_string: bool = True
) -> Dict:
    """
    Automatically generate DQX quality checks based on DataFrame schema.
    
    Rules:
    1. Columns with 'id' in name: check for null/empty
    2. String columns: check for null/empty
    3. Date columns: validate date format (auto-detect from sample)
    4. Timestamp columns: validate timestamp format (auto-detect from sample)
    5. Non-negative columns: check >= 0
    6. Non-positive columns: check <= 0
    
    Parameters:
    -----------
    df : DataFrame
        The Spark DataFrame to analyze
    date_columns : List[str], optional
        List of column names that contain dates
    timestamp_columns : List[str], optional
        List of column names that contain timestamps
    non_negative_columns : List[str], optional
        List of numeric columns that must be >= 0
    non_positive_columns : List[str], optional
        List of numeric columns that must be <= 0
    sample_size : int, default=10
        Number of rows to sample for date/timestamp format detection
    return_yaml_string : bool, default=False
        If True, returns YAML string. If False, returns list of dicts.
    
    Returns:
    --------
    List[Dict] or str
        Quality checks as list of dictionaries or YAML string
    
    Examples:
    ---------
    >>> df = spark.table("my_table")
    >>> checks = generate_quality_checks(
    ...     df=df,
    ...     date_columns=["order_date", "ship_date"],
    ...     timestamp_columns=["created_at", "updated_at"],
    ...     non_negative_columns=["price", "quantity", "amount"],
    ...     non_positive_columns=["discount"]
    ... )
    >>> print(yaml.dump(checks, default_flow_style=False))
    """
    
    # Initialize lists
    date_columns = date_columns or []
    timestamp_columns = timestamp_columns or []
    non_negative_columns = non_negative_columns or []
    non_positive_columns = non_positive_columns or []
    
    checks = []
    
    # Get schema information
    schema = df.schema
    columns = df.columns
    
    # Sample data for format detection
    sample_df = df.limit(sample_size)
    
    print("=" * 80)
    print("GENERATING QUALITY CHECKS")
    print("=" * 80)
    
    # Track which columns we've already added checks for
    processed_columns = set()
    
    # Rule 1: ID columns - must not be null or empty
    id_columns = [col for col in columns if 'id' in col.lower()]
    if id_columns:
        print(f"\n Rule 1: ID Columns (not null/empty): {id_columns}")
        checks.append({
            'check': {
                'function': 'is_not_null_and_not_empty',
                'for_each_column': id_columns
            },
            'criticality': 'error',
            'name': 'id_columns_required'
        })
        processed_columns.update(id_columns)
    
    # Rule 2: String columns - check for null or empty
    string_columns = [
        field.name for field in schema.fields 
        if isinstance(field.dataType, StringType) 
        and field.name not in processed_columns
    ]
    if string_columns:
        print(f"\n Rule 2: String Columns (not null/empty): {string_columns}")
        checks.append({
            'check': {
                'function': 'is_not_null_and_not_empty',
                'for_each_column': string_columns
            },
            'criticality': 'warn',  # Warning for non-ID strings
            'name': 'string_columns_not_empty'
        })
        processed_columns.update(string_columns)
    
    # Rule 3: Date columns - validate date format
    if date_columns:
        print(f"\n Rule 3: Date Columns: {date_columns}")
        for date_col in date_columns:
            if date_col not in columns:
                print(f"  ⚠ Warning: Column '{date_col}' not found in DataFrame")
                continue
            
            # Detect date format from sample
            date_format = _detect_date_format(sample_df, date_col)
            print(f"  • {date_col}: detected format = {date_format}")
            
            check = {
                'check': {
                    'function': 'is_valid_date',
                    'arguments': {
                        'column': date_col
                    }
                },
                'criticality': 'error',
                'name': f'{date_col}_valid_date'
            }
            
            # Add date_format if detected
            if date_format:
                check['check']['arguments']['date_format'] = date_format
            
            checks.append(check)
            processed_columns.add(date_col)
    
    # Rule 4: Timestamp columns - validate timestamp format
    if timestamp_columns:
        print(f"\n Rule 4: Timestamp Columns: {timestamp_columns}")
        for ts_col in timestamp_columns:
            if ts_col not in columns:
                print(f"  ⚠ Warning: Column '{ts_col}' not found in DataFrame")
                continue
            
            # Detect timestamp format from sample
            ts_format = _detect_timestamp_format(sample_df, ts_col)
            print(f"  • {ts_col}: detected format = {ts_format}")
            
            check = {
                'check': {
                    'function': 'is_valid_timestamp',
                    'arguments': {
                        'column': ts_col
                    }
                },
                'criticality': 'error',
                'name': f'{ts_col}_valid_timestamp'
            }
            
            # Add timestamp_format if detected
            if ts_format:
                check['check']['arguments']['timestamp_format'] = ts_format
            
            checks.append(check)
            processed_columns.add(ts_col)
    
    # Rule 5: Non-negative columns (>= 0)
    if non_negative_columns:
        print(f"\n Rule 5: Non-Negative Columns (>= 0): {non_negative_columns}")
        for col in non_negative_columns:
            if col not in columns:
                print(f"  ⚠ Warning: Column '{col}' not found in DataFrame")
                continue
            
            checks.append({
                'check': {
                    'function': 'is_not_less_than',
                    'arguments': {
                        'column': col,
                        'limit': 0
                    }
                },
                'criticality': 'error',
                'name': f'{col}_non_negative'
            })
            processed_columns.add(col)
    
    # Rule 6: Non-positive columns (<= 0)
    if non_positive_columns:
        print(f"\n Rule 6: Non-Positive Columns (<= 0): {non_positive_columns}")
        for col in non_positive_columns:
            if col not in columns:
                print(f"  ⚠ Warning: Column '{col}' not found in DataFrame")
                continue
            
            checks.append({
                'check': {
                    'function': 'is_not_greater_than',
                    'arguments': {
                        'column': col,
                        'limit': 0
                    }
                },
                'criticality': 'error',
                'name': f'{col}_non_positive'
            })
            processed_columns.add(col)
    
    print(f"\n" + "=" * 80)
    print(f"SUMMARY: Generated {len(checks)} quality checks")
    print("=" * 80)
    
    if return_yaml_string:
        return yaml.dump(checks, default_flow_style=False, sort_keys=False)
    else:
        return checks


def _detect_date_format(df: DataFrame, column: str) -> Optional[str]:
    """
    Detect date format from sample data.
    Returns the most common date format pattern.
    """
    try:
        # Get sample values (non-null)
        sample_values = df.select(column).filter(f"{column} IS NOT NULL").limit(10).collect()
        
        if not sample_values:
            return None
        
        # Common date formats to try
        date_formats = [
            'yyyy-MM-dd',
            'MM/dd/yyyy',
            'dd/MM/yyyy',
            'yyyy/MM/dd',
            'yyyyMMdd',
            'dd-MM-yyyy',
            'MM-dd-yyyy'
        ]
        
        # Check which format matches most samples
        format_matches = {fmt: 0 for fmt in date_formats}
        
        for row in sample_values:
            value_str = str(row[0])
            
            # Simple pattern matching
            if re.match(r'\d{4}-\d{2}-\d{2}', value_str):
                format_matches['yyyy-MM-dd'] += 1
            elif re.match(r'\d{2}/\d{2}/\d{4}', value_str):
                format_matches['MM/dd/yyyy'] += 1
            elif re.match(r'\d{4}/\d{2}/\d{2}', value_str):
                format_matches['yyyy/MM/dd'] += 1
            elif re.match(r'\d{8}', value_str):
                format_matches['yyyyMMdd'] += 1
        
        # Return format with most matches
        best_format = max(format_matches.items(), key=lambda x: x[1])
        return best_format[0] if best_format[1] > 0 else 'yyyy-MM-dd'  # default
        
    except Exception as e:
        print(f"  ⚠ Could not detect date format for {column}: {str(e)}")
        return 'yyyy-MM-dd'  # default fallback


def _detect_timestamp_format(df: DataFrame, column: str) -> Optional[str]:
    """
    Detect timestamp format from sample data.
    Returns the most common timestamp format pattern.
    """
    try:
        # Get sample values (non-null)
        sample_values = df.select(column).filter(f"{column} IS NOT NULL").limit(10).collect()
        
        if not sample_values:
            return None
        
        # Common timestamp formats to try
        timestamp_formats = [
            'yyyy-MM-dd HH:mm:ss',
            'yyyy-MM-dd HH:mm:ss.SSS',
            'MM/dd/yyyy HH:mm:ss',
            'yyyy-MM-dd\'T\'HH:mm:ss',
            'yyyy-MM-dd\'T\'HH:mm:ss.SSS\'Z\''
        ]
        
        # Check which format matches most samples
        format_matches = {fmt: 0 for fmt in timestamp_formats}
        
        for row in sample_values:
            value_str = str(row[0])
            
            # Simple pattern matching
            if re.match(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+', value_str):
                format_matches['yyyy-MM-dd HH:mm:ss.SSS'] += 1
            elif re.match(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}', value_str):
                format_matches['yyyy-MM-dd HH:mm:ss'] += 1
            elif re.match(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}', value_str):
                format_matches['yyyy-MM-dd\'T\'HH:mm:ss'] += 1
        
        # Return format with most matches
        best_format = max(format_matches.items(), key=lambda x: x[1])
        return best_format[0] if best_format[1] > 0 else 'yyyy-MM-dd HH:mm:ss'  # default
        
    except Exception as e:
        print(f"  ⚠ Could not detect timestamp format for {column}: {str(e)}")
        return 'yyyy-MM-dd HH:mm:ss'  # default fallback

# COMMAND ----------

# MAGIC %md
# MAGIC ## Example Usage

# COMMAND ----------

# MAGIC %md
# MAGIC ### Example 1: Basic Usage - Let it Auto-Detect

# COMMAND ----------

# Load a table
table = f'''samples.bakehouse.media_customer_reviews'''
df = spark.table(table)

# Generate checks (auto-detects ID and string columns)
checks = generate_quality_checks(df,timestamp_columns=["review_date"],)

# View as YAML
print(checks)

# COMMAND ----------


# DEFINE MINIMAL CHECKS - Just test if ID exists
yaml_string = f"""{checks}"""  # Use a different variable name!

minimal_checks = yaml.safe_load(yaml_string)  # Now yaml is still the module


# Validate the check definition
status = DQEngine.validate_checks(minimal_checks)
print(f"Check validation: {status}")

# COMMAND ----------



# COMMAND ----------

# MAGIC %md
# MAGIC ### Example 2: Specify Date and Numeric Columns

# COMMAND ----------

# Load a table
df = spark.table("hive_metastore.dbt_dev_raw.raw_orders")

# Generate checks with custom rules
checks = generate_quality_checks(
    df=df,
    timestamp_columns=["ORDERED_AT"],  # Specify date columns
    non_negative_columns=["SUBTOTAL"],  # Must be >= 0
    sample_size=10  # Number of rows to sample for format detection
)

# View as YAML
print(yaml.dump(checks, default_flow_style=False))

# COMMAND ----------

# First create an INSTANCE
dq_engine = DQEngine(ws, observer=observer)

# Then call the method on the INSTANCE
validated_df, observation = dq_engine.apply_checks_by_metadata(df, checks)
metrics = observation.get

# COMMAND ----------

# MAGIC %md
# MAGIC ### Example 3: Complete Example with All Rules

# COMMAND ----------

# Load your table
df = spark.table("hive_metastore.dbt_dev_raw.raw_customers")

# Generate comprehensive checks
checks = generate_quality_checks(
    df=df,
    date_columns=["registration_date", "birth_date"],  # If you have these
    timestamp_columns=["created_at", "updated_at"],  # If you have these
    non_negative_columns=["age", "total_orders"],  # Must be >= 0
    non_positive_columns=["discount_amount"],  # Must be <= 0 (if discount is negative)
    sample_size=20  # Sample 20 rows for format detection
)

# View the generated checks
print("\n" + "="*80)
print("GENERATED YAML CHECKS:")
print("="*80)
print(yaml.dump(checks, default_flow_style=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Apply the Generated Checks

# COMMAND ----------

from databricks.labs.dqx.engine import DQEngine
from databricks.labs.dqx.metrics_observer import DQMetricsObserver
from databricks.sdk import WorkspaceClient

# Initialize DQX engine
ws = WorkspaceClient()
observer = DQMetricsObserver(name="auto_generated_checks")
dq_engine = DQEngine(ws, observer=observer)

# Validate the generated checks
status = DQEngine.validate_checks(checks)
print(f"Check validation: {status}")

# Apply the checks
validated_df, observation = dq_engine.apply_checks_by_metadata(df, checks)

# Get results
result_count = validated_df.count()
metrics = observation.get

print("\n" + "="*80)
print("QUALITY CHECK RESULTS")
print("="*80)
print(f"Total rows: {metrics.get('input_row_count')}")
print(f"Errors: {metrics.get('error_row_count')}")
print(f"Warnings: {metrics.get('warning_row_count')}")
print("="*80)

# Show sample errors
errors_df = validated_df.filter("size(_errors) > 0")
if errors_df.count() > 0:
    print("\nSample rows with errors:")
    display(errors_df.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save Generated Checks to File (Optional)

# COMMAND ----------

# Save checks as YAML file for reuse
yaml_string = yaml.dump(checks, default_flow_style=False)

# Option 1: Save to DBFS
dbutils.fs.put("/FileStore/dqx_checks/raw_customers_checks.yaml", yaml_string, overwrite=True)
print("✓ Checks saved to: /FileStore/dqx_checks/raw_customers_checks.yaml")

# Option 2: Display in notebook
print("\n" + "="*80)
print("YAML CONTENT (copy to external file if needed):")
print("="*80)
print(yaml_string)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Batch Process Multiple Tables

# COMMAND ----------

# Define your tables and their specific rules
tables_config = {
    "hive_metastore.dbt_dev_raw.raw_customers": {
        "date_columns": [],
        "timestamp_columns": [],
        "non_negative_columns": [],
        "non_positive_columns": []
    },
    "hive_metastore.dbt_dev_raw.raw_orders": {
        "date_columns": ["ordered_at"],
        "timestamp_columns": [],
        "non_negative_columns": [],
        "non_positive_columns": []
    },
    "hive_metastore.dbt_dev_raw.raw_products": {
        "date_columns": [],
        "timestamp_columns": [],
        "non_negative_columns": ["price"],
        "non_positive_columns": []
    }
}

# Generate checks for all tables
all_checks = {}

for table_name, config in tables_config.items():
    print(f"\n{'='*80}")
    print(f"Processing: {table_name}")
    print('='*80)
    
    try:
        df = spark.table(table_name)
        checks = generate_quality_checks(df, **config)
        all_checks[table_name] = checks
        
        print(f"\n✓ Generated {len(checks)} checks for {table_name}")
        
    except Exception as e:
        print(f"✗ Error processing {table_name}: {str(e)}")

# Display summary
print("\n" + "="*80)
print("BATCH PROCESSING SUMMARY")
print("="*80)
for table_name, checks in all_checks.items():
    print(f"{table_name}: {len(checks)} checks")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Helper: Quick Column Discovery

# COMMAND ----------

def discover_table_columns(table_name: str) -> Dict:
    """
    Quick helper to discover column types in your table.
    Helps you identify which columns to pass to generate_quality_checks().
    """
    df = spark.table(table_name)
    
    id_cols = []
    string_cols = []
    date_cols = []
    timestamp_cols = []
    numeric_cols = []
    
    for field in df.schema.fields:
        col_name = field.name
        col_type = field.dataType
        
        if 'id' in col_name.lower():
            id_cols.append(col_name)
        
        if isinstance(col_type, StringType):
            string_cols.append(col_name)
        elif isinstance(col_type, DateType):
            date_cols.append(col_name)
        elif isinstance(col_type, TimestampType):
            timestamp_cols.append(col_name)
        elif isinstance(col_type, (IntegerType, LongType, FloatType, DoubleType, DecimalType)):
            numeric_cols.append(col_name)
    
    print(f"\nTable: {table_name}")
    print("="*80)
    print(f"ID columns: {id_cols}")
    print(f"String columns: {string_cols}")
    print(f"Date columns: {date_cols}")
    print(f"Timestamp columns: {timestamp_cols}")
    print(f"Numeric columns: {numeric_cols}")
    print("="*80)
    
    return {
        'id_columns': id_cols,
        'string_columns': string_cols,
        'date_columns': date_cols,
        'timestamp_columns': timestamp_cols,
        'numeric_columns': numeric_cols
    }

# Example usage
discover_table_columns("hive_metastore.dbt_dev_raw.raw_orders")
