# Databricks notebook source

# COMMAND ----------
# Perform feature engineering on the cleaned dataset.

from pyspark.sql import SparkSession
from pathlib import Path

from src.data import DataLoader, FeatureEngineer
from src.utils.config import Config

spark = SparkSession.builder.getOrCreate()
loader = DataLoader(spark)

# Load the cleaned data saved in the previous step
clean_path = Path(Config.processed_data_path) / "cleaned_data"
clean_df = spark.read.format("delta").load(str(clean_path))

# TODO: specify the numeric and categorical columns for your problem
numeric_cols = ["numeric_feature1", "numeric_feature2"]  # replace with actual column names
categorical_cols = ["categorical_feature1"]  # replace with actual column names
label_col = "label"  # replace with your label column

engineer = FeatureEngineer(numeric_cols, categorical_cols, label_col)
fe_df, fe_model = engineer.fit_transform(clean_df)

# Optionally save the engineered features for use in training
loader.save_processed(fe_df, name="features_data")

print(f"Feature engineering complete; data now has {fe_df.count()} rows and a features column")
