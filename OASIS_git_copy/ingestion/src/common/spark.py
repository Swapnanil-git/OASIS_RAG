from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.utils import AnalysisException
from typing import Optional


def get_spark(app_name: Optional[str] = None) -> SparkSession:
#    Returns an active SparkSession.
#    Sets app name if provided (safe for Databricks jobs).
    builder = SparkSession.builder
    if app_name:
        builder = builder.appName(app_name)

    return builder.getOrCreate()

def build_volume_path(
    catalog: str,
    schema: str,
    volume: str,
    *subpaths: str
) -> str:
#    Build a Unity Catalog volume path.
#    Example:
#    oasis_uc, system, landing, doctype_01
#    ->
#    /Volumes/oasis_uc/system/landing/doctype_01
    base = f"/Volumes/{catalog}/{schema}/{volume}"
    if subpaths:
        return "/".join([base, *subpaths])
    return base

def build_checkpoint_path(
    catalog: str,
    schema: str,
    volume: str,
    pipeline: str,
    doctype: str
) -> str:
#    Standardized checkpoint path builder.
#   Example:    /Volumes/oasis_uc/system/checkpoint/bronze_autoloader/doctype_01
    return (
        f"/Volumes/{catalog}/{schema}/{volume}/"
        f"{pipeline}/{doctype}"
    )

def start_available_now_stream(
    df: DataFrame,
    checkpoint_path: str,
    target_table: str
):
    #Starts an availableNow streaming write to Delta table.
    return (
        df.writeStream
        .format("delta")
        .option("checkpointLocation", checkpoint_path)
        .trigger(availableNow=True)
        .outputMode("append")
        .toTable(target_table)
    )

def await_termination(query, timeout: Optional[int] = None):

#    Await termination of a streaming query.

    if timeout:
        query.awaitTermination(timeout)
    else:
        query.awaitTermination()


