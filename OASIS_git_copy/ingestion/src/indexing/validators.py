from pyspark.sql import SparkSession
from pyspark.sql.Types import ArrayType, FloatType, StringType
from typing import Optional, List, Row
from src.common.logging import get_logger
from src.common.paths import rag_ingestion
from src.common.config import RAGPipelineConfig
from src.common.spark import get_spark

class IndexValidationError(Exception):
    pass

def vaidate_gold_for_indexing(
    table_name:str,
    expected_dim:int,
    expected_model:str,
    primary_key:str = "chunk_id",
    embedding_column:str= "embedding",
    embedding_model_colimn:str = "embedding_model",
) -> None:
    spark = get_spark()
    logger = get_logger()
    df = spark.table(table_name)
    schema = df.schema

    logger.info(f"Starting validation for Gold Table:{table_name}")

    #Check if Table exists
    if not spark.catalog.tableExists(table_name):
        raise IndexValidationError(f"Gold Table {table_name} does not exist")

    #Primary key validation
    if primary_key not in schema.fieldNames():
        raise IndexValidationError(f"Primary Key column missing")

    pk_field = schema[primary_key]
    if not isinstance(pk_field.dataType,StringType):
        raise IndexValidationError(f"Primary key {pk_field} must be string")

    logger.info("Primary Key Validation passed")

    #Embedding column validation
    if embedding_column not in schema.fieldNames():
        raise IndexValidationError(f"Embedding Column [{embedding_column}] missing")
    embedding_field = schema[embedding_column]
    if not isinstance(embedding_field.dataType,ArrayType):
        raise IndexValidationError("Embedding column must be -Array- of Float")
    if not isinstance(embedding_field.dataType.elementType,FloatType):
        raise IndexValidationError("Embedding Field must be Array of -Float-")

    #Embedding dimension validation
    sample = (
        df.select(embedding_column)
        .where(f"{embedding_column} IS NOT NULL")
        .limit(1)
        .collect()       
    )

    if sample:
        actual_dim = len(sample[0][embedding_column])
        if actual_dim != expected_dim:
            raise IndexValidationError(f"Embedding dimension mismatch. Expected:{expected_dim} Actual:{actual_dim}")
    else:
        logger.warning("Gold Table has no non-null embeddings yet")
    logger.info("Embedding Dimension checks passed")

    #CDF Validation
    tbl_props:List[Row] = spark.sql(f"SHOW TBLPROPERTIES `{table_name}`").collect()

    cdf_enabled = any(
        row.key == "delta.enableChangeDataFeed" and row.value.lower() == "true"
        for row in tbl_props)
    if not cdf_enabled:
        raise IndexValidationError(f"Gold Table {table_name} does not have CDF enabled")
    
    logger.info("CDF Validation passed")



    return