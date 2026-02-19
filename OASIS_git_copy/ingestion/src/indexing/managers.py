from src.common.logging import get_logger
from src.common.spark import get_spark
from databricks.vector_search_client import VectorSearchClient
from typing import Dict, Any
import time

class IndexManagerError(Exception):
    pass

class IndexManager:
    def __init__(self):
      self.vsc = VectorSearchClient()
      self.logger = get_logger()
      self.spark = get_spark()

    def ensure_endpoint(self,endpoint_name:str)->None:
        self.logger.info("Ensuring endpoint exists")
        endpoints = self.client.list_endpoints().get("endpoints",[])
        existing_names = [e["name"] for e in endpoints]

        if endpoint_name in existing_names:
            self.logger.info("Endpoint already exists")
            return
        
        self.logger.info("Creating Vector Endpoint")
        try:
            self.client.create_endpoint(
                name=endpoint_name,
                endpoint_type="STANDARD"
            )
        except Exception as e:
            raise IndexManagerError(
                f"Failed to create vector endpoint: {str(e)}"
            )

        self.logger.info("Vector endpoint created successfully.")

    def ensure_delta_sync_index(
        self,
        endpoint_name: str,
        index_name: str,
        source_table: str,
        primary_key: str,
        embedding_column: str,
        embedding_dim: int,
    ) -> None:
        """
        Ensures Delta Sync index exists and matches expected configuration.
        Does NOT recreate if exists.
        """

        self.logger.info(f"Ensuring index exists: {index_name}")

        indexes = self.client.list_indexes(
            endpoint_name=endpoint_name
        ).get("vector_indexes", [])

        existing_names = [idx["name"] for idx in indexes]

        if index_name in existing_names:
            self.logger.info("Index already exists. Validating configuration.")
            self._validate_existing_index(
                endpoint_name,
                index_name,
                source_table,
                primary_key,
                embedding_column,
                embedding_dim
            )
            return

        self.logger.info("Creating Delta Sync index...")

        try:
            self.client.create_delta_sync_index(
                endpoint_name=endpoint_name,
                index_name=index_name,
                source_table_name=source_table,
                primary_key=primary_key,
                embedding_vector_column=embedding_column,
                embedding_dimension=embedding_dim,
                sync_mode="DELTA_SYNC"
            )
        except Exception as e:
            raise IndexManagerError(
                f"Failed to create Delta Sync index: {str(e)}"
            )

        self.logger.info("Delta Sync index created successfully.")

    #Existing Index Validation
    def _validate_existing_index(
        self,
        endpoint_name: str,
        index_name: str,
        expected_table: str,
        expected_pk: str,
        expected_embedding_column: str,
        expected_dim: int,
    ) -> None:
        """
        Validates that existing index matches expected configuration.
        Fails if drift detected.
        """

        desc = self.client.describe_index(
            endpoint_name=endpoint_name,
            index_name=index_name
        )

        config = desc.get("delta_sync_index_spec", {})

        actual_table = config.get("source_table_name")
        actual_pk = config.get("primary_key")
        actual_embedding_column = config.get("embedding_vector_column")
        actual_dim = config.get("embedding_dimension")

        drift_errors = []

        if actual_table != expected_table:
            drift_errors.append(
                f"Source table mismatch: {actual_table} != {expected_table}"
            )

        if actual_pk != expected_pk:
            drift_errors.append(
                f"Primary key mismatch: {actual_pk} != {expected_pk}"
            )

        if actual_embedding_column != expected_embedding_column:
            drift_errors.append(
                f"Embedding column mismatch: "
                f"{actual_embedding_column} != {expected_embedding_column}"
            )

        if actual_dim != expected_dim:
            drift_errors.append(
                f"Embedding dimension mismatch: "
                f"{actual_dim} != {expected_dim}"
            )

        if drift_errors:
            raise IndexManagerError(
                "Index configuration drift detected:\n"
                + "\n".join(drift_errors)
            )

        self.logger.info("Existing index configuration validated successfully.")

    #Incremental Sync Trigger
    def trigger_incremental_sync(
        self,
        endpoint_name: str,
        index_name: str,
        max_wait_seconds: int = 600
    ) -> Dict[str, Any]:
        """
        Triggers Delta Sync and waits until index becomes ONLINE.

        Returns:
            sync metadata dict
        """

        self.logger.info("Triggering incremental sync...")

        start_time = time.time()

        try:
            self.client.sync_index(
                endpoint_name=endpoint_name,
                index_name=index_name
            )
        except Exception as e:
            raise IndexManagerError(
                f"Failed to trigger sync: {str(e)}"
            )

        # Poll status
        while True:
            desc = self.client.describe_index(
                endpoint_name=endpoint_name,
                index_name=index_name
            )

            status = desc.get("status")

            if status == "ONLINE":
                break

            if status == "FAILED":
                raise IndexManagerError(
                    f"Index sync failed: {desc}"
                )

            elapsed = time.time() - start_time
            if elapsed > max_wait_seconds:
                raise IndexManagerError(
                    f"Sync timeout after {max_wait_seconds} seconds."
                )

            time.sleep(5)

        duration = time.time() - start_time

        self.logger.info(
            f"Index sync completed successfully in {duration:.2f} seconds."
        )

        return {
            "sync_duration_seconds": duration,
            "final_status": "ONLINE"
        }