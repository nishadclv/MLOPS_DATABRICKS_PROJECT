# Databricks notebook source

# COMMAND ----------
# Train a classification model using the engineered features.

from pyspark.sql import SparkSession
from pathlib import Path

from src.data import DataLoader
from src.models import ModelTrainer
from src.utils.config import Config

spark = SparkSession.builder.getOrCreate()
loader = DataLoader(spark)

# Load engineered features generated in the previous step
features_path = Path(Config.processed_data_path) / "features_data"
features_df = spark.read.format("delta").load(str(features_path))

trainer = ModelTrainer(label_col="label", features_col="features")

# Train a logistic regression model; adjust hyper‑parameters as needed
model = trainer.train(features_df, model_type="logistic_regression", params={"maxIter": 20})

print("Model trained successfully.")
