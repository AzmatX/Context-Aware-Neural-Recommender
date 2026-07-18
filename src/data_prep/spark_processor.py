from pyspark.sql import SparkSession
from pyspark.sql.functions import col, datediff, to_date

class SparkDataProcessor:
    def __init__(self, app_name="H&M_DataProcessor"):
        self.spark = SparkSession.builder.appName(app_name).getOrCreate()

    def load_data(self, transactions_path, articles_path):
        print("Loading H&M transaction data...")
        transactions = self.spark.read.csv(transactions_path, header=True, inferSchema=True)
        articles = self.spark.read.csv(articles_path, header=True, inferSchema=True)
        return transactions, articles

    def clean_and_featurize(self, transactions):
        # Handle missing values and cold-start scenarios
        return transactions.dropna()
