# train_model.py (updated: city_or_county uses FeatureHasher)
# Run with: spark-submit scripts/train_model.py

import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, CountVectorizer, FeatureHasher
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F

# -------------------------
# 1. Initialize Spark
# -------------------------
spark = SparkSession.builder \
    .appName("GunViolencePredictionSparkML") \
    .config("spark.sql.shuffle.partitions", "8") \
    .getOrCreate()

print("✅ Spark session started!")

try:
    # -------------------------
    # 2. Load and clean data
    # -------------------------
    data_path = "data/mass_shootings.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"CSV not found at {data_path} (cwd={os.getcwd()})")

    df = spark.read.csv(data_path, header=True, inferSchema=True)

    # Require essential columns
    required_columns = ["victims_killed", "victims_injured", "latitude", "longitude", "incident_characteristics"]
    missing_required = [c for c in required_columns if c not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns in CSV: {missing_required}")

    # Drop incomplete rows
    df = df.dropna(subset=["victims_killed", "victims_injured", "latitude", "longitude", "incident_characteristics"])

    # Ensure correct numeric types
    for col_name in ["latitude", "longitude", "victims_killed", "victims_injured"]:
        if col_name in df.columns:
            df = df.withColumn(col_name, col(col_name).cast("double"))

    # Tokenize incident_characteristics
    df = df.withColumn(
        "incident_characteristics_array",
        F.split(F.trim(F.col("incident_characteristics")), r",\s*")
    )

    # Handle city_or_county (hash-based encoding)
    if "city_or_county" not in df.columns:
        df = df.withColumn("city_or_county", F.lit("unknown_city"))

    hasher = FeatureHasher(
        inputCols=["city_or_county"],
        outputCol="city_or_county_hashed",
        numFeatures=128  # adjust up/down if dataset is huge/small
    )

    # Drop unwanted column
    if "date_fixed" in df.columns:
        df = df.drop("date_fixed")

    # Fill numeric nulls
    numeric_cols = [c for c in ["latitude", "longitude", "victims_killed", "victims_injured"] if c in df.columns]
    if numeric_cols:
        df = df.na.fill({c: 0.0 for c in numeric_cols})

    df = df.repartition(8)

    # -------------------------
    # 3. Feature transformations
    # -------------------------
    cv = CountVectorizer(
        inputCol="incident_characteristics_array",
        outputCol="incident_characteristics_vector",
        binary=True,
        minDF=2
    )

    indexer_cols = [c for c in ["state"] if c in df.columns]
    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_indexed", handleInvalid="keep") for c in indexer_cols]

    # Assemble features
    assembler_inputs = []
    if "state" in df.columns:
        assembler_inputs.append("state_indexed")
    for c in ["latitude", "longitude"]:
        if c in df.columns:
            assembler_inputs.append(c)

    assembler_inputs += ["city_or_county_hashed", "incident_characteristics_vector"]

    assembler = VectorAssembler(
        inputCols=assembler_inputs,
        outputCol="features",
        handleInvalid="keep"
    )

    # -------------------------
    # 4. Training function
    # -------------------------
    def train_and_evaluate(target_col, save_path):
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataframe")

        df_local = df.withColumn(target_col, col(target_col).cast("double"))

        print(f"\n🚀 Training model for {target_col}...")

        rf = RandomForestRegressor(
            featuresCol="features",
            labelCol=target_col,
            seed=42,
            maxBins=128
        )

        stages = [cv, hasher] + indexers + [assembler, rf]
        pipeline = Pipeline(stages=stages)

        paramGrid = (
            ParamGridBuilder()
            .addGrid(rf.numTrees, [100, 200])
            .addGrid(rf.maxDepth, [5, 10])
            .build()
        )

        evaluator = RegressionEvaluator(
            labelCol=target_col,
            predictionCol="prediction",
            metricName="mae"
        )

        crossval = CrossValidator(
            estimator=pipeline,
            estimatorParamMaps=paramGrid,
            evaluator=evaluator,
            numFolds=3,
            parallelism=2
        )

        train_df, test_df = df_local.randomSplit([0.8, 0.2], seed=42)
        cv_model = crossval.fit(train_df)

        predictions = cv_model.transform(test_df)
        mae = evaluator.evaluate(predictions)
        print(f"📊 MAE for {target_col}: {mae:.4f}")

        model_dir = os.path.dirname(save_path)
        if model_dir and not os.path.exists(model_dir):
            os.makedirs(model_dir, exist_ok=True)

        cv_model.bestModel.write().overwrite().save(save_path)
        print(f"✅ Model saved at {save_path}\n")

    # -------------------------
    # 5. Train both models
    # -------------------------
    train_and_evaluate("victims_killed", "models/model_victims_killed_spark")
    train_and_evaluate("victims_injured", "models/model_victims_injured_spark")

    print("🎯 Both models trained and saved successfully!")

finally:
    try:
        spark.stop()
    except Exception:
        pass
