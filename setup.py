from setuptools import find_packages, setup

setup(
    name="mlops_databricks_project",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "pyspark>=3.3.0",
        "mlflow>=2.0.0",
    ],
    extras_require={"dev": ["pytest"]},
    python_requires=">=3.8",
)