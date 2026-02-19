from pyspark.sql import DataFrame
from pyspark.sql.functions import (
     input_file_name, current_timestamp,
     lit, col, sha2, concat_ws, array
 )
import os, sys
project_root = os.path.abspath("../..")
if project_root not in sys.path:
    sys.path.append(project_root)
from src.common.config import RAGPipelineConfig
from src.common.logging import get_logger

logger = get_logger("bronze_autoloader")

def read_with_autoloader(spark, landing_path: str, checkpoint_path: str, document_type: str)->DataFrame:

    logger.info(f"Starting Auto Loader read for doctype={document_type}")
    df = (
        spark.readStream
        .format("cloudFiles")
        .option("cloudFiles.format", "binaryFile")
        .option("cloudFiles.includeExistingFiles", "true")
        .option("cloudFiles.maxFilesPerTrigger", 1000)
        .option("recursiveFileLookup", "true")
        .load(landing_path)
    )
    roles = []
    if document_type in ("doctype_01", "doctype_02"):
        roles = ["scheduler", "supervisor", "developer"]
    elif document_type == "doctype_03":
        roles = ["supervisor", "developer"]
    elif document_type == "doctype_04":
        roles = ["developer"]
    else:
        roles = []

    df = df.withColumn("allowed_roles", array([lit(r) for r in roles]))
    enriched_df = (
        df
        .withColumn("document_type", lit(document_type))
        .withColumn("source_path", col("_metadata.file_path"))
        .withColumn("ingestion_timestamp", current_timestamp())
        .withColumn(
            "document_id",
            sha2(
                concat_ws("::", col("path"), col("modificationTime")),
                256
            )
        )
    )
    return enriched_df

def write_to_bronze(
    df: DataFrame,
    checkpoint_path: str,
    bronze_table: str
):
    #Write stream to Bronze Delta table using availableNow.
    logger.info(f"Writing to Bronze table: {bronze_table}")
    (
        df.writeStream
        .format("delta")
        .option("checkpointLocation", checkpoint_path)
        .trigger(availableNow=True)
        .outputMode("append")
        .toTable(bronze_table)
    )