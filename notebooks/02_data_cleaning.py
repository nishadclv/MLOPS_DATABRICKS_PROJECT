# Databricks notebook source

# COMMAND ----------
# Load raw data and perform basic cleaning operations.

from pyspark.sql import SparkSession
from src.data import DataLoader, DataPreprocessor

spark = SparkSession.builder.getOrCreate()
loader = DataLoader(spark)
preproc = DataPreprocessor()

raw_df = loader.load_raw("your_data.csv", file_format="csv", inferSchema=True, header=True)

# Drop rows with any nulls and duplicates
df_no_nulls = preproc.drop_nulls(raw_df)
df_clean = preproc.drop_duplicates(df_no_nulls)

# Save cleaned data to processed area for subsequent steps
loader.save_processed(df_clean, name="cleaned_data")

print(f"Cleaned data has {df_clean.count()} rows after removing nulls and duplicates")
