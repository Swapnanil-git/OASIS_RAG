import hashlib
from typing import List, Dict
import pandas as pd

from pyspark.sql import DataFrame
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    TimestampType,
    MapType,
)

from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser

from src.processing.cleaners import (
    preprocess_document_content,
    clean_chunk_text,
)
from src.processing.validators import (
    validate_chunk,
    validate_document,
)

# ============================================================
# Silver Table Contract
# ============================================================

def get_silver_schema() -> StructType:
    return StructType([
        StructField("chunk_id", StringType(), False),
        StructField("document_id", StringType(), False),
        StructField("document_type", StringType(), False),
        StructField("chunk_index", IntegerType(), False),
        StructField("content", StringType(), False),
        StructField("created_at",TimestampType(),False),
        StructField("source_path", StringType(), False),
        StructField("metadata", MapType(StringType(), StringType()), False),
        StructField("ingestion_timestamp", TimestampType(), False),
    ])


# ============================================================
# Public Entry Point
# ============================================================

def chunk_documents(bronze_df: DataFrame) -> DataFrame:
    print(f"DEBUG: Rows to process: {bronze_df.count()}") #swp
    
    # Check if the grouping column actually has values
    distinct_types = [row[0] for row in bronze_df.select("document_type").distinct().collect()]
    print(f"DEBUG: Found document types: {distinct_types}") 

    if not distinct_types:
        print("ERROR: No document types found. applyInPandas will not trigger!")
        return bronze_df # Or return empty with schema

    return (
        bronze_df
        .groupBy("document_type")
        .applyInPandas(process_batch, schema=get_silver_schema())
    )


# ============================================================
# Batch Processor (Streaming Micro-batch Safe)
# ============================================================

def process_batch(pdf: pd.DataFrame) -> pd.DataFrame:
    """
    Runs inside Spark executor.
    Receives micro-batch grouped by document_type.
    """
    outputs = []
    
    # Define columns explicitly to prevent KeyError if the DataFrame is empty
    columns = [
        "chunk_id", "document_id", "document_type", "chunk_index", 
        "chunk_text", "source_path", "metadata", "ingestion_timestamp"
    ]
    for _, row in pdf.iterrows():
        # 1️⃣ Document-Level Preprocessing
        cleaned_text = preprocess_document_content(row["content"])
        print("DEBUG: Text Cleaned") #swp

        if not validate_document(cleaned_text, row["document_type"]):
            continue

        # 2️⃣ Route to Doctype Chunker
        chunks = route_by_doctype(row, cleaned_text)

        # 3️⃣ Build Final Rows
        for idx, chunk_obj in enumerate(chunks):
            raw_text = chunk_obj["text"]
            enriched_metadata = chunk_obj.get("extra_metadata", {})

            cleaned_chunk = clean_chunk_text(raw_text)
            
            metadata = build_metadata(
                row=row,
                chunk_index=idx,
                extra_metadata=enriched_metadata
            )
            
            if validate_chunk(cleaned_chunk, row["document_type"], metadata):
                
                chunk_id = generate_chunk_id(
                    row["document_id"],
                    idx,
                    cleaned_chunk
                )
                
                outputs.append({
                    "chunk_id": chunk_id,
                    "document_id": row["document_id"],
                    "document_type": row["document_type"],
                    "chunk_index": idx,
                    "chunk_text": cleaned_chunk,
                    "source_path": row["source_path"],
                    "metadata": metadata,
                    "ingestion_timestamp": row["ingestion_timestamp"],
                })

    # Always return a DataFrame with the correct columns
    if not outputs:
        return pd.DataFrame(columns=columns)
        
    return pd.DataFrame(outputs)

# ============================================================
# Router
# ============================================================

def route_by_doctype(row: pd.Series,
                     cleaned_text: str) -> List[Dict]:
    
    print(f"DEBUG: inside route by doctype") #swp
    doc_type = row["document_type"]
    if doc_type == "doctype_01":
        return chunk_doctype_01(row, cleaned_text)

    elif doc_type == "doctype_02":
        return chunk_doctype_02(row, cleaned_text)

    elif doc_type == "doctype_03":
        return chunk_doctype_03(row, cleaned_text)

    elif doc_type == "doctype_04":
        return chunk_doctype_04(row, cleaned_text)

    else:
        raise ValueError(f"Unsupported document_type: {doc_type}")


# ============================================================
# Doctype-Specific Chunkers
# ============================================================

def chunk_doctype_01(row: pd.Series,
                     cleaned_text: str) -> List[Dict]:
    """
    Markdown structure-aware chunking using LlamaIndex.
    """

    parser = MarkdownNodeParser()

    document = Document(
        text=cleaned_text,
        metadata={
            "document_id": row["document_id"],
            "document_type": row["document_type"],
            "source_path": row["source_path"],
        }
    )

    nodes = parser.get_nodes_from_documents([document])

    chunks = []

    for node in nodes:
        chunks.append({
            "text": node.text,
            "extra_metadata": {
                "header": str(node.metadata.get("header", "")),
                "subheader": str(node.metadata.get("subheader", "")),
            }
        })

    return chunks


def chunk_doctype_02(row: pd.Series,
                     cleaned_text: str) -> List[Dict]:
    return simple_paragraph_split(cleaned_text)


def chunk_doctype_03(row: pd.Series,
                     cleaned_text: str) -> List[Dict]:
    return simple_fixed_split(cleaned_text, 1000, 200)


def chunk_doctype_04(row: pd.Series,
                     cleaned_text: str) -> List[Dict]:
    return simple_paragraph_split(cleaned_text)


# ============================================================
# Generic Splitters
# ============================================================

def simple_paragraph_split(text: str) -> List[Dict]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return [{"text": p, "extra_metadata": {}} for p in paragraphs]


def simple_fixed_split(text: str,
                       chunk_size: int,
                       overlap: int) -> List[Dict]:

    chunks = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        chunk_text = text[start:end]

        chunks.append({
            "text": chunk_text,
            "extra_metadata": {}
        })

        start = end - overlap

    return chunks


# ============================================================
# Metadata Builder
# ============================================================

def build_metadata(row: pd.Series,
                   chunk_index: int,
                   extra_metadata: Dict[str, str]) -> Dict[str, str]:

    metadata = {
        "document_type": str(row["document_type"]),
        "document_id": str(row["document_id"]),
        "chunk_index": str(chunk_index),
        "source_path": str(row["source_path"]),
    }

    metadata.update(extra_metadata)

    return metadata


# ============================================================
# Deterministic ID Generator
# ============================================================

def generate_chunk_id(document_id: str,
                      chunk_index: int,
                      text: str) -> str:
    print("about to confirm")
    raw = f"{document_id}|{chunk_index}|{text}"
    print(f"generation confirmed: {raw}")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
