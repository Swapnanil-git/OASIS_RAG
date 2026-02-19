from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    MapType,
    TimestampType,
    ArrayType,
    FloatType,
)

def get_gold_schema() -> StructType:
    return StructType([
        StructField("chunk_id", StringType(), False),
        StructField("document_id", StringType(), True),
        StructField("document_type", StringType(), True),
        StructField("chunk_index", IntegerType(), True),
        StructField("content", StringType(), True),
        StructField("created_at",TimestampType(),True),
        StructField("source_path",StringType(),True),
        StructField("metadata", MapType(StringType(), StringType()), True),
        StructField("ingestion_timestamp", TimestampType(), True),

        StructField("embedding", ArrayType(FloatType()), False),
        StructField("embedding_model", StringType(), False),
        StructField("embedding_timestamp", TimestampType(), False),
    ])
