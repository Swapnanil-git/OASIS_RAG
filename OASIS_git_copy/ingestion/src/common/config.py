# src/common/config.py

from dataclasses import dataclass, field
from src.common.paths import SystemVolumes, DeltaTables
from typing import Optional
from pyspark.sql import SparkSession


@dataclass(frozen=True)
class RAGPipelineConfig:
    # Environment
    env: str = "dev"

    # Storage & Contracts
    system_volumes: SystemVolumes = SystemVolumes()
    delta_tables: DeltaTables = DeltaTables()

    # -----------------------------
    # Streaming / Ingestion Controls
    # -----------------------------
    autoloader_format: str = "cloudFiles"
    max_files_per_trigger: int = 1000
    use_available_now: bool = True


    # -----------------------------
    # Embedding Controls (Gold)
    # -----------------------------
    embedding_model: str = "databricks-bge-large-en"
    embedding_dim: int = 1024
    embedding_batch_size: int = 1000
    embedding_max_retries: int = 3
    embedding_retry_backoff_base: int = 1000
    # Used to force re-embedding when model changes
    embedding_model_version: str = "v1"

    # -----------------------------
    # Data Quality / Safety
    # -----------------------------
    drop_empty_chunks: bool = True
    deduplicate_chunks: bool = True

    
    # Delta Change Data Feed (CDF)
    # -----------------------------
    # If True, we will verify CDF is on for target tables and enable it when missing.
    enable_cdf: bool = True
    cdf_start_version: Optional[int] = 0

    # =====================================================
    # Helper Methods (Required for Gold Notebook)
    # =====================================================
    def get_silver_table(self) -> str:
        return self.delta_tables.silver_table

    def get_gold_table(self) -> str:
        return self.delta_tables.gold_table
    
    def ensure_cdf_enabled(self, spark: SparkSession, table_name: str) -> None:
        #Idempotent check included
        if not self.enable_cdf:
            return

        spark.sql(f"""
            ALTER TABLE {table_name}
            SET TBLPROPERTIES (delta.enableChangeDataFeed = true)
        """)

    def build_cdf_reader(self, spark: SparkSession, table_name: str):
        """
        Returns DataFrame reader configured for CDF if enabled.
        """
        reader = spark.read.format("delta")

        if self.enable_cdf:
            reader = reader.option("readChangeFeed", "true")

            if self.cdf_start_version is not None:
                reader = reader.option(
                    "startingVersion",
                    self.cdf_start_version
                )
        return reader.table(table_name)
    
    def should_use_cdf(self) -> bool:
        return self.enable_cdf
    
    



