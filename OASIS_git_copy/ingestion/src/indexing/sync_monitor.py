from databricks.vector_search.client import VectorSearchClient
from pyspark.sql import SparkSession
from typing import Dict, Any, Optional
from src.common.spark import get_spark
from src.common.logging import get_logger
import time

class SyncMonitorError(Exception):
    pass

class SyncMonitor:
    def __init__(self):
      self.vsc = VectorSearchClient()
      self.logger = get_logger()
      self.spark = get_spark()
   
    def validate_index_online(
        self,
        endpoint_name: str,
        index_name: str
        ) -> Dict[str, Any]:

        desc = self.client.describe_index(
            endpoint_name=endpoint_name,
            index_name=index_name
        )

        status = desc.get("status")

        if status != "ONLINE":
            raise SyncMonitorError(
                f"Index not ONLINE. Current status: {status}"
            )

        self.logger.info("Index is ONLINE.")

        return desc
    

    def validate_row_parity(
        self,
        endpoint_name: str,
        index_name: str,
        gold_table: str,
        tolerance_ratio: float = 0.001  # 0.1% tolerance
        ) -> Dict[str, Any]:

        gold_count = self.spark.table(gold_table).count()

        desc = self.client.describe_index(
            endpoint_name=endpoint_name,
            index_name=index_name
        )

        index_count = desc.get("indexed_row_count")

        if index_count is None:
            raise SyncMonitorError(
                "Unable to retrieve indexed_row_count from index."
            )

        difference = abs(gold_count - index_count)

        allowed_difference = max(1, int(gold_count * tolerance_ratio))

        if difference > allowed_difference:
            raise SyncMonitorError(
                f"Row parity validation failed. "
                f"Gold: {gold_count}, Index: {index_count}"
            )

        self.logger.info(
            f"Row parity validation passed. "
            f"Gold: {gold_count}, Index: {index_count}"
        )

        return {
            "gold_row_count": gold_count,
            "index_row_count": index_count,
            "difference": difference
        }

    def validate_index_dimension(
        self,
        endpoint_name: str,
        index_name: str,
        expected_dim: int
        ) -> None:

        desc = self.client.describe_index(
            endpoint_name=endpoint_name,
            index_name=index_name
        )

        spec = desc.get("delta_sync_index_spec", {})
        actual_dim = spec.get("embedding_dimension")

        if actual_dim != expected_dim:
            raise SyncMonitorError(
                f"Index dimension mismatch. "
                f"Expected: {expected_dim}, Found: {actual_dim}"
            )

        self.logger.info("Index dimension validation passed.")

    def retrieval_smoke_test(
        self,
        endpoint_name: str,
        index_name: str,
        gold_table: str,
        embedding_column: str = "embedding",
        top_k: int = 3
        ) -> Dict[str, Any]:

        sample = (
            self.spark.table(gold_table)
            .select(embedding_column)
            .where(f"{embedding_column} IS NOT NULL")
            .limit(1)
            .collect()
        )

        if not sample:
            raise SyncMonitorError(
                "No embeddings available for retrieval smoke test."
            )

        query_vector = sample[0][embedding_column]

        start = time.time()

        results = self.client.similarity_search(
            endpoint_name=endpoint_name,
            index_name=index_name,
            query_vector=query_vector,
            num_results=top_k
        )

        latency = time.time() - start

        data_array = results.get("result", {}).get("data_array", [])

        if len(data_array) == 0:
            raise SyncMonitorError(
                "Similarity search returned zero results."
            )

        self.logger.info(
            f"Retrieval smoke test passed. "
            f"Latency: {latency:.4f}s, Results: {len(data_array)}"
        )

        return {
            "latency_seconds": latency,
            "returned_results": len(data_array)
        }

    # ---------------------------------------------------------
    # 5️⃣ Full Sync Validation Workflow
    # ---------------------------------------------------------

    def run_full_validation(
        self,
        endpoint_name: str,
        index_name: str,
        gold_table: str,
        expected_dim: int,
        embedding_column: str = "embedding"
        ) -> Dict[str, Any]:

        self.logger.info("Starting full sync validation workflow.")

        desc = self.validate_index_online(endpoint_name, index_name)

        dimension_check = self.validate_index_dimension(
            endpoint_name,
            index_name,
            expected_dim
        )

        parity_metrics = self.validate_row_parity(
            endpoint_name,
            index_name,
            gold_table
        )

        retrieval_metrics = self.retrieval_smoke_test(
            endpoint_name,
            index_name,
            gold_table,
            embedding_column
        )

        result = {
            "status": "SUCCESS",
            "parity": parity_metrics,
            "retrieval": retrieval_metrics
        }

        self.logger.info("Full sync validation completed successfully.")

        return result