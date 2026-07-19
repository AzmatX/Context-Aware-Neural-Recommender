from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, DateType
from pyspark.sql.functions import col, count, when, isnan, isnull, datediff, to_date, avg, broadcast
from pyspark.sql import functions as F
import logging

# Setup logging for production monitoring
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class HMDataProcessor:
    def __init__(self, app_name="HM_Neural_Recommender", shuffle_partitions=200):
        """Initialize Production-Grade PySpark Session with Optimized Memory Configs."""
        self.spark = SparkSession.builder \
            .appName(app_name) \
            .config("spark.driver.memory", "8g") \
            .config("spark.executor.memory", "8g") \
            .config("spark.sql.shuffle.partitions", str(shuffle_partitions)) \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .getOrCreate()
        logger.info(f"Spark Session initialized successfully (v{self.spark.version})")

    def define_schemas(self):
        """Explicit schema definition for performance & type safety on massive H&M data."""
        transactions_schema = StructType([
            StructField("t_dat", DateType(), True),   # Transaction date
            StructField("customer_id", StringType(), True),
            StructField("article_id", StringType(), True),
            StructField("price", DoubleType(), True),
            StructField("sales_channel_id", IntegerType(), True)
        ])
        customers_schema = StructType([
            StructField("customer_id", StringType(), True),
            StructField("club_member_status", StringType(), True),
            StructField("fashion_news_frequency", StringType(), True),
            StructField("age", IntegerType(), True),
            StructField("postal_code", StringType(), True)
        ])
        articles_schema = StructType([
            StructField("article_id", StringType(), True),
            StructField("product_code", IntegerType(), True),
            StructField("prod_name", StringType(), True),
            StructField("product_type_name", StringType(), True),
            StructField("colour_group_name", StringType(), True),
            StructField("garment_group_name", StringType(), True)
        ])
        return transactions_schema, customers_schema, articles_schema

    def load_data(self, transactions_path, articles_path, customers_path):
        """Load large-scale datasets with pre-defined schemas."""
        logger.info("Loading datasets with strict schema...")
        trans_schema, cust_schema, art_schema = self.define_schemas()
        
        self.transactions = self.spark.read.csv(transactions_path, header=True, schema=trans_schema)
        self.articles = self.spark.read.csv(articles_path, header=True, schema=art_schema)
        self.customers = self.spark.read.csv(customers_path, header=True, schema=cust_schema)
        
        # Cache massive data immediately to avoid repeated reads
        self.transactions.cache()
        self.customers.cache()
        self.articles.cache()
        logger.info(f"Data loaded: {self.transactions.count()} transactions found.")
        return self.transactions, self.articles, self.customers

    def handle_missing_values_and_cold_start(self):
        """
        Advanced imputation and cold-start mitigation.
        - Handle nulls in customer demographics.
        - Drop incomplete transaction rows (cold-start avoidance).
        - Identify popular items for cold-start users (Fallback strategy).
        """
        logger.info("Processing missing values & cold-start logic...")
        
        # 1. Impute missing Customer age with statistical median, and missing status with 'ACTIVE'
        avg_age = self.customers.select(avg(col("age"))).collect()[0][0]
        self.customers = self.customers.fillna({
            'age': int(avg_age or 25),
            'club_member_status': 'ACTIVE',
            'fashion_news_frequency': 'None'
        })
        
        # 2. Handle missing critical IDs (Cold-start noise reduction)
        self.transactions = self.transactions.dropna(subset=['customer_id', 'article_id', 'price'])
        
        # 3. Cold-Start Fallback: Pre-compute the top 50 most popular articles globally
        #    These will be served to brand new users with zero history.
        popular_items = self.transactions.groupBy("article_id") \
            .agg(count("article_id").alias("purchase_count")) \
            .orderBy(col("purchase_count").desc()) \
            .limit(50) \
            .select("article_id") \
            .rdd.map(lambda row: row.article_id).collect()
            
        logger.info(f"Cold-Start Fallback ready: {len(popular_items)} popular items computed.")
        self.cold_start_items = popular_items
        
        logger.info("Missing values and cold-start preparation complete.")
        return self.customers, self.transactions, self.cold_start_items

    def run_etl_pipeline(self, trans_path, art_path, cust_path):
        """End-to-end execution pipeline."""
        self.load_data(trans_path, art_path, cust_path)
        self.handle_missing_values_and_cold_start()
        self.spark.stop()

if __name__ == "__main__":
    processor = HMDataProcessor()
    # Provide the exact paths when H&M dataset is locally available
    # processor.run_etl_pipeline("data/raw/transactions_train.csv", "data/raw/articles.csv", "data/raw/customers.csv")
    logger.info("Data Processor structure initialized successfully.")
