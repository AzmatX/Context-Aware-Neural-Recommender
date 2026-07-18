from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta

default_args = {
    'owner': 'azmat',
    'depends_on_past': False,
    'start_date': datetime(2026, 7, 18),
    'retries': 1,
    'retry_delay': timedelta(minutes=5)
}

with DAG('recsys_training_dag', default_args=default_args, schedule_interval='@daily', catchup=False) as dag:
    
    def run_spark_etl():
        print("Running PySpark ETL job...")
    
    def train_two_tower():
        print("Training Two-Tower Model...")

    t1 = PythonOperator(task_id='run_spark_etl', python_callable=run_spark_etl)
    t2 = PythonOperator(task_id='train_two_tower', python_callable=train_two_tower)

    t1 >> t2
