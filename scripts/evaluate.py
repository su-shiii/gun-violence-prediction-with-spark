# evaluate_model.py
# Run with: spark-submit scripts/evaluate_model.py

import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

# -------------------------
# 1. Initialize Spark
# -------------------------
spark = SparkSession.builder \
    .appName("GunViolenceModelEvaluation") \
    .config("spark.sql.shuffle.partitions", "8") \
    .getOrCreate()

print("✅ Spark session started for evaluation!")

# -------------------------
# 2. Load data
# -------------------------
data_path = "data/mass_shootings.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"CSV not found at {data_path} (cwd={os.getcwd()})")

df = spark.read.csv(data_path, header=True, inferSchema=True)

# Drop rows missing targets or required inputs
df = df.dropna(subset=["victims_killed", "victims_injured", "latitude", "longitude", "incident_characteristics"])

# Ensure numeric types
for c in ["victims_killed", "victims_injured", "latitude", "longitude"]:
    df = df.withColumn(c, col(c).cast("double"))

# Recreate array column
df = df.withColumn(
    "incident_characteristics_array",
    F.split(F.trim(F.col("incident_characteristics")), r",\s*")
)

# Dummy column if missing
if "city_or_county" not in df.columns:
    df = df.withColumn("city_or_county", F.lit("Unknown"))

# -------------------------
# 3. Load both trained models
# -------------------------
models = {
    "victims_killed": "models/model_victims_killed_spark",
    "victims_injured": "models/model_victims_injured_spark"
}

# -------------------------
# 4. Define evaluation function
# -------------------------
def evaluate_model(predictions, target_col):
    # Drop nulls and bad rows
    predictions = predictions.dropna(subset=[target_col, "prediction"])
    predictions = predictions.filter(~F.isnan("prediction"))
    predictions = predictions.withColumn("prediction", col("prediction").cast("double"))
    predictions.cache()

    # Evaluators
    evaluator_rmse = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="rmse")
    evaluator_mae = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="mae")
    evaluator_r2 = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="r2")

    # Compute metrics
    rmse = evaluator_rmse.evaluate(predictions)
    mae = evaluator_mae.evaluate(predictions)
    r2 = evaluator_r2.evaluate(predictions)
    corr = predictions.stat.corr(target_col, "prediction")

    print(f"\n📊 Evaluation for {target_col}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R²: {r2:.4f}")
    print(f"Pearson correlation: {corr:.4f}")
    print("✅ Done.\n")

# -------------------------
# 5. Evaluate both models sequentially
# -------------------------
for target_col, model_path in models.items():
    print(f"\n🔹 Evaluating model for: {target_col}")
    if not os.path.exists(model_path):
        print(f"⚠️ Model not found at {model_path}, skipping...\n")
        continue

    try:
        model = PipelineModel.load(model_path)
        predictions = model.transform(df).select(target_col, "prediction")

        if predictions.count() == 0:
            print(f"⚠️ No predictions generated for {target_col}! Possibly schema mismatch.\n")
        else:
            evaluate_model(predictions, target_col)

    except Exception as e:
        print(f"❌ Error evaluating {target_col}: {e}\n")
        continue  # <-- ensures the next model still runs

print("🏁 Evaluation complete for all models!\n")
spark.stop()
