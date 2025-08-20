# Databricks notebook source

# COMMAND ----------
# Initialise a Spark session and load the raw data.  Adjust the file name as
# appropriate for your use case.

from pyspark.sql import SparkSession
from src.data import DataLoader

spark = SparkSession.builder.getOrCreate()
loader = DataLoader(spark)

# Replace 'your_data.csv' with the name of a file placed under the raw data path.
df = loader.load_raw("your_data.csv", file_format="csv", inferSchema=True, header=True)

# COMMAND ----------
# Display basic information about the DataFrame.  In Databricks use display(df)
df.printSchema()
print(f"Number of rows: {df.count()}")
df.describe().show()

# Use display() or other Databricks visualisations as needed when running in the notebook.