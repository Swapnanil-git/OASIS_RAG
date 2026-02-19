# src/common/paths.py

from dataclasses import dataclass

PIPELINE_NAMESPACE = "rag_ingestion"

@dataclass(frozen=True)
class SystemVolumes:
    # Volumes used for pipeline operation (NOT business data)
    catalog: str = "oasis_uc"
    schema: str = "system"

    @property
    def base(self) -> str:
        return f"/Volumes/{self.catalog}/{self.schema}/{PIPELINE_NAMESPACE}"

    @property
    def landing(self) -> str:
        # Auto Loader watches this path
        return f"{self.base}/landing"

    @property
    def checkpoints(self) -> str:
        # Streaming checkpoints per stage
        return f"{self.base}/checkpoints"

    @property
    def logs(self) -> str:
        # Structured logs / metrics
        return f"{self.base}/logs"

@dataclass(frozen=True)
class DeltaTables:
    # Managed Delta tables – stage contracts
    catalog: str = "oasis_uc"
    schema: str = "rag"

    @property
    def bronze(self) -> str:
        return f"{self.catalog}.{self.schema}.bronze_documents"

    @property
    def silver(self) -> str:
        return f"{self.catalog}.{self.schema}.silver_chunks"

    @property
    def gold(self) -> str:
        return f"{self.catalog}.{self.schema}.gold_embeddings"
    
# Convenient exported constants/APIs

SYSTEM_VOLUMES = SystemVolumes()
DELTA_TABLES = DeltaTables()

BRONZE_TABLE = DELTA_TABLES.bronze
SILVER_TABLE = DELTA_TABLES.silver
GOLD_TABLE = DELTA_TABLES.gold

# Optional convenience paths for volumes:
LANDING_PATH = SYSTEM_VOLUMES.landing
CHECKPOINTS_PATH = SYSTEM_VOLUMES.checkpoints
LOGS_PATH = SYSTEM_VOLUMES.logs

