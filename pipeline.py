import os
import random
from datetime import datetime, timedelta
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, window, hour, sum as _sum

def run_pipeline():
    # Inisialisasi SparkSession
    spark = SparkSession.builder \
        .appName("SmartCampusAttendance") \
        .getOrCreate()

    # 1. Generate Data
    data = []
    # Gedung sesuai studi kasus ganjil
    buildings = ["Fakultas Sains dan Teknologi", "Perpustakaan", "Auditorium"] 
    
    # Membuat data 100 menit ke belakang
    base_time = datetime.now()
    for b in buildings:
        for i in range(100):
            timestamp = base_time - timedelta(minutes=100 - i)
            attendance_count = random.randint(20, 300) # Random 20-300 mahasiswa
            data.append((timestamp, b, attendance_count))

    # Mendefinisikan schema
    columns = ["timestamp", "building", "attendance_count"]
    df = spark.createDataFrame(data, columns)

    # 2. Spark Transformation
    # Total mahasiswa per gedung
    df_total = df.groupBy("building").agg(_sum("attendance_count").alias("total_attendance"))
    
    # Tren kehadiran per 20 menit
    df_trend = df.groupBy("building", window("timestamp", "20 minutes")).agg(_sum("attendance_count").alias("attendance_count"))
    df_trend = df_trend.withColumn("window_start", col("window.start")).drop("window")

    # Dataset AI berbasis jam
    df_ml = df.withColumn("hour", hour("timestamp")).groupBy("hour").agg(_sum("attendance_count").alias("attendance_count"))

    # 3. Parquet Storage dengan Absolute Path
    base_dir = os.path.abspath(os.getcwd())
    output_dir = os.path.join(base_dir, "output")
    
    path_total = os.path.join(output_dir, "attendance_total")
    path_time = os.path.join(output_dir, "attendance_time")
    path_ml = os.path.join(output_dir, "ml_attendance")

    # Simpan ke Parquet
    df_total.write.mode("overwrite").parquet(path_total)
    df_trend.write.mode("overwrite").parquet(path_time)
    df_ml.write.mode("overwrite").parquet(path_ml)

    print(f"Pipeline Selesai! Data Parquet tersimpan di: {output_dir}")
    spark.stop()

if __name__ == "__main__":
    run_pipeline()