import pandas as pd
import time
import random
from pyspark.sql import DataFrame
from pyspark.sql.functions import current_timestamp, lit
from pyspark.sql.types import ArrayType, FloatType, List
from typing import Iterator
import mlflow.deployments
from src.common.config import RAGPipelineConfig
from src.common.logging import get_logger
logger = get_logger(__name__)


MODEL_NAME = RAGPipelineConfig.embedding_model
EMBEDDING_DIM = RAGPipelineConfig.embedding_dim
MODEL_VERSION = RAGPipelineConfig.embedding_model_version

BATCH_SIZE = RAGPipelineConfig.embedding_batch_size
MAX_RETRIES = RAGPipelineConfig.embedding_max_retries
RETRY_BACKOFF_BASE = RAGPipelineConfig.embedding_retry_backoff_base


def _predict_with_retry(client, batch: List[str]) -> List[List[float]]:
    attempt = 0
    while attempt <= MAX_RETRIES:
        try:
            start_time = time.perf_counter()

            response = client.predict(
                endpoint=MODEL_NAME,
                inputs={"input": batch}
            )

            duration = time.perf_counter() - start_time

            raw_data = response.get("data", [])
            if not raw_data:
                logger.error(f"Model returned empty data. Response keys: {list(response.keys())}")
                raise ValueError("Empty embedding response from model endpoint")

            vectors = []
            for item in raw_data:
                if "embedding" not in item:
                    raise ValueError(f"Invalid embedding item format: {item}")
                vectors.append(item["embedding"])

            logger.debug(f"Batch inference successful. Latency: {duration:.3f}s. Rows: {len(batch)}")

            return vectors

        except Exception as e:
            attempt += 1
            if attempt > MAX_RETRIES:
                logger.error(
                    f"CRITICAL: Embedding failed after {MAX_RETRIES} retries. "
                    f"Batch size: {len(batch)}. Error: {str(e)}"
                )
                raise

            sleep_time = (RETRY_BACKOFF_BASE ** attempt) + random.uniform(0, 0.5)
            logger.warning(
                f"RETRY {attempt}/{MAX_RETRIES} | Endpoint: {MODEL_NAME} | "
                f"Error: {type(e).__name__} | Sleeping {sleep_time:.2f}s"
            )
            time.sleep(sleep_time)

def _embed_partition(iterator: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    # Initialize client once per partition
    logger.info("Partition processing started. Initializing MLflow deployment client.")
    try:
        client = mlflow.deployments.get_deploy_client("databricks")
    except Exception as e:
        logger.error(f"Failed to initialize MLflow client on worker: {str(e)}")
        raise

    for batch_idx, pdf in enumerate(iterator):
        row_count = len(pdf)
        logger.info(f"Processing Pandas PDF chunk #{batch_idx} with {row_count} rows.")
        
        pdf = pdf.copy()
        pdf["content"] = pdf["content"].fillna("").astype(str)
        
        # Masking and filtering
        valid_mask = pdf["content"].str.strip() != ""
        valid_indices = pdf[valid_mask].index.tolist()
        num_valid = len(valid_indices)
        
        logger.info(f"Filtered {row_count - num_valid} empty/whitespace rows in chunk #{batch_idx}.")
        
        embeddings = [None] * row_count
        
        if valid_indices:
            contents = pdf.loc[valid_mask, "content"].tolist()
            
            for start in range(0, num_valid, BATCH_SIZE):
                end = min(start + BATCH_SIZE, num_valid)
                batch = contents[start:end]
                
                try:
                    vectors = _predict_with_retry(client, batch)
                    
                    # Validation
                    if len(vectors) != len(batch):
                        raise ValueError(f"Shape mismatch: Sent {len(batch)} inputs, got {len(vectors)} vectors.")

                    for i, vector in enumerate(vectors):
                        if len(vector) != EMBEDDING_DIM:
                            raise ValueError(f"Dimension mismatch at batch index {i}. Expected {EMBEDDING_DIM}, got {len(vector)}")

                    # Map vectors back to original PDF indices
                    batch_indices = valid_indices[start:end]
                    for idx, vector in zip(batch_indices, vectors):
                        embeddings[idx] = vector
                        
                except Exception as e:
                    logger.error(f"Failure in batch {start}-{end} of chunk #{batch_idx}: {str(e)}")
                    raise

        pdf["embedding"] = embeddings
        pdf["embedding_model"] = MODEL_NAME
        pdf["embedding_model_version"] = MODEL_VERSION
        
        logger.info(f"Successfully processed PDF chunk #{batch_idx}.")
        yield pdf

def embed_chunks(df: DataFrame) -> DataFrame:
    logger.info(f"Transforming Spark DataFrame with model: {MODEL_NAME}")
    
    # Use standard schema addition to avoid type errors
    output_schema = df.schema \
        .add("embedding", ArrayType(FloatType()), True) \
        .add("embedding_model", "string", True)

    result = (
        df
        .mapInPandas(_embed_partition, schema=output_schema)
        .withColumn("embedding_timestamp", current_timestamp())
    )
    return result