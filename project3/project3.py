"""
Project III: Cancer Diagnosis using Spark MLLib
Algorithms: Random Forest Classifier + Logistic Regression
Dataset: Breast Cancer Wisconsin (569 samples, 30 features)
"""

import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier, LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml import Pipeline

# Spark Session
spark = SparkSession.builder \
    .appName("Project3_CancerDiagnosis") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")


# Load & Inspect Data
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "project3_data.csv")

df = spark.read.csv(DATA_PATH, header=True, inferSchema=True)

print(f"\n[Data] Loaded {df.count()} rows × {len(df.columns)} columns")
print("[Data] Label distribution:")
df.groupBy("diagnosis").count().show()

# Preprocessing

df = df.withColumn("label", when(col("diagnosis") == "M", 1.0).otherwise(0.0))

feature_cols = [c for c in df.columns if c not in ("id", "diagnosis", "label")]
print(f"[Data] Feature columns ({len(feature_cols)}): {feature_cols[:5]} ... {feature_cols[-3:]}")

assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")

scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                        withStd=True, withMean=True)

# 4 Train / Test Split
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
print(f"\n[Split] Train: {train_df.count()} | Test: {test_df.count()} (80/20)")

def evaluate_model(model, test_data, model_name):
    predictions = model.transform(test_data)

    mc_eval = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction"
    )
    bin_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )

    accuracy  = mc_eval.evaluate(predictions, {mc_eval.metricName: "accuracy"})
    precision = mc_eval.evaluate(predictions, {mc_eval.metricName: "weightedPrecision"})
    recall    = mc_eval.evaluate(predictions, {mc_eval.metricName: "weightedRecall"})
    f1        = mc_eval.evaluate(predictions, {mc_eval.metricName: "f1"})
    auc       = bin_eval.evaluate(predictions)

    print(f"\n{'─'*50}")
    print(f"  Results: {model_name}")
    print(f"{'─'*50}")
    print(f"  Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  AUC-ROC   : {auc:.4f}")
    print(f"{'─'*50}")

    return {"model": model_name, "accuracy": accuracy, "precision": precision,
            "recall": recall, "f1": f1, "auc": auc}

# 6 Random Forest — with 5 fold Cross Validation
print("\n[Training] Random Forest (5-fold CV) ...")

rf = RandomForestClassifier(labelCol="label", featuresCol="features", seed=42)

rf_pipeline = Pipeline(stages=[assembler, scaler, rf])

rf_param_grid = ParamGridBuilder() \
    .addGrid(rf.numTrees, [50, 100]) \
    .addGrid(rf.maxDepth, [5, 10]) \
    .build()

rf_cv = CrossValidator(
    estimator=rf_pipeline,
    estimatorParamMaps=rf_param_grid,
    evaluator=MulticlassClassificationEvaluator(labelCol="label", metricName="f1"),
    numFolds=5,
    seed=42
)

rf_cv_model = rf_cv.fit(train_df)
best_rf = rf_cv_model.bestModel

# Best hyperparameters
rf_stage = best_rf.stages[-1]
print(f"  Best numTrees : {rf_stage.getNumTrees}")
print(f"  Best maxDepth : {rf_stage._java_obj.getMaxDepth()}")

rf_results = evaluate_model(best_rf, test_df, "Random Forest")

# Feature importances
importances = rf_stage.featureImportances
top_features = sorted(zip(feature_cols, importances), key=lambda x: -x[1])[:5]
print("\n  Top 5 Feature Importances (Random Forest):")
for feat, imp in top_features:
    print(f"    {feat:<35} {imp:.4f}")

lr = LogisticRegression(labelCol="label", featuresCol="features",
                        maxIter=200, family="binomial")

lr_pipeline = Pipeline(stages=[assembler, scaler, lr])

lr_param_grid = ParamGridBuilder() \
    .addGrid(lr.regParam,     [0.01, 0.1]) \
    .addGrid(lr.elasticNetParam, [0.0, 0.5]) \
    .build()

lr_cv = CrossValidator(
    estimator=lr_pipeline,
    estimatorParamMaps=lr_param_grid,
    evaluator=MulticlassClassificationEvaluator(labelCol="label", metricName="f1"),
    numFolds=5,
    seed=42
)

lr_cv_model = lr_cv.fit(train_df)
best_lr = lr_cv_model.bestModel
lr_stage = best_lr.stages[-1]
print(f"  Best regParam      : {lr_stage.getRegParam()}")
print(f"  Best elasticNet    : {lr_stage.getElasticNetParam()}")

lr_results = evaluate_model(best_lr, test_df, "Logistic Regression")


# Comparison

print("  COMPARISON SUMMARY")
header = f"{'Metric':<18} {'Random Forest':>18} {'Logistic Regression':>20}"
print(header)
print("-" * len(header))
for metric in ["accuracy", "precision", "recall", "f1", "auc"]:
    rf_val = rf_results[metric]
    lr_val = lr_results[metric]
    winner = "← RF" if rf_val > lr_val else "← LR"
    print(f"  {metric.capitalize():<16} {rf_val:>18.4f} {lr_val:>20.4f}  {winner}")
print("=" * 60)

spark.stop()
print("\n[Done] Spark session stopped.")