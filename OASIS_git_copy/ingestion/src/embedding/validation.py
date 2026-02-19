from pyspark.sql import DataFrame
from pyspark.sql.functions import udf
from pyspark.sql.functions import size, col
from pyspark.sql.types import BooleanType, StructType
from Typing import Set
import math

EXPECTED_DIMENSION = 1024
MIN_NORM = 0.01

def _vector_norm(v):
    return math.sqrt(sum(x * x for x in v))

def _is_valid_vector(v):
    if v is None:
        return False

    if len(v) != EXPECTED_DIMENSION:
        return False
    norm = _vector_norm(v)
    if norm < MIN_NORM:
        return False

    return True

vector_valid_udf = udf(_is_valid_vector, BooleanType())

def validate_embeddings(df: DataFrame) -> DataFrame:
    return (
        df
        #chunk_id not null
        .filter(col("chunk_id").isNotNull())
        #embedding exists
        .filter(col("embedding").isNotNull())
        #embedding size == 1024
        .filter(size(col("embedding")) == EXPECTED_DIMENSION)
        .filter(vector_valid_udf(col("embedding")))
    )

#Schema Validation check before merging
def _schema_to_dict(schema: StructType) -> dict:
    return {field.name: field.dataType for field in schema.fields}


def validate_schema_contract(
    source_df: DataFrame,
    target_df: DataFrame,
    strict_types: bool = True
) -> None:
    """
    Validates that source_df schema matches target_df schema.

    Raises ValueError if:
        - Missing columns
        - Extra columns
        - Type mismatch (if strict_types=True)
    """

    source_schema = _schema_to_dict(source_df.schema)
    target_schema = _schema_to_dict(target_df.schema)

    source_cols: Set[str] = set(source_schema.keys())
    target_cols: Set[str] = set(target_schema.keys())

    missing_in_target = source_cols - target_cols
    missing_in_source = target_cols - source_cols

    if missing_in_target:
        raise ValueError(
            f"Schema violation: Columns in source but not in target: {missing_in_target}"
        )

    if missing_in_source:
        raise ValueError(
            f"Schema violation: Columns in target but not in source: {missing_in_source}"
        )

    if strict_types:
        type_mismatches = []
        for col in source_cols:
            if source_schema[col] != target_schema[col]:
                type_mismatches.append(
                    f"{col}: source={source_schema[col]}, target={target_schema[col]}"
                )

        if type_mismatches:
            raise ValueError(
                "Schema type mismatch detected:\n" + "\n".join(type_mismatches)
            )