# Databricks notebook source

# COMMAND ----------
# Evaluate the trained model on a held‑out dataset or the same training data.

from pyspark.sql import SparkSession
from pathlib import Path

from src.data import DataLoader
from src.models import ModelTrainer, ModelEvaluator
from src.utils.config import Config

spark = SparkSession.builder.getOrCreate()
loader = DataLoader(spark)

# Load features data
features_path = Path(Config.processed_data_path) / "features_data"
features_df = spark.read.format("delta").load(str(features_path))

# In this example we retrain a model and evaluate it on the same data.  In
# practice you should split the data into training and test sets.
trainer = ModelTrainer(label_col="label", features_col="features")
model = trainer.train(features_df, model_type="logistic_regression", params={"maxIter": 20})

predictions = model.transform(features_df)

evaluator = ModelEvaluator(label_col="label", prediction_col="prediction")
metrics = evaluator.evaluate_binary(predictions)

print(f"Evaluation metrics: {metrics}")
