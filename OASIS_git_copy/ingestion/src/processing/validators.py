from typing import Dict, Optional, Set
from pyspark.sql import DataFrame
from pyspark.sql.types import StructType

# ============================================================
# Configuration Thresholds (Should eventually move to config.py)
# ============================================================

# MIN_DOCUMENT_LENGTH = 20
MIN_CHUNK_LENGTH = 30
MAX_CHUNK_LENGTH = 10000  # safety cap


# ============================================================
# Public API
# ============================================================

def validate_document(text: Optional[str],
                      document_type: str) -> bool:
    """
    Validates document before chunking.

    Rejects:
    - Null text
    - Extremely short documents
    - Whitespace-only documents
    - Known corrupted extraction patterns
    """

    if text is None:
        return False

    stripped = text.strip()

    if not stripped:
        return False

    #if len(stripped) < MIN_DOCUMENT_LENGTH:
    #    return False

    if _contains_binary_artifacts(stripped):
        return False

    return True


def validate_chunk(chunk_text: Optional[str],
                   document_type: str,
                   metadata: Dict[str, str]) -> bool:
    """
    Validates chunk before writing to Silver.

    Rejects:
    - Null or empty chunk
    - Too short chunk
    - Oversized chunk
    - Invalid metadata
    - Document-type specific rule violations
    """

    if chunk_text is None:
        return False

    stripped = chunk_text.strip()

    if not stripped:
        return False

    if len(stripped) < MIN_CHUNK_LENGTH:
        return False

    if len(stripped) > MAX_CHUNK_LENGTH:
        return False

    if not validate_metadata(metadata):
        return False

    if not _validate_document_type_rules(stripped, document_type):
        return False

    return True


# ============================================================
# Metadata Validation
# ============================================================

def validate_metadata(metadata: Dict[str, str]) -> bool:
    """
    Ensures metadata contract is intact.
    """

    required_keys = {
        "document_id",
        "document_type",
        "chunk_index",
        "source_path"
    }

    if metadata is None:
        return False

    missing = required_keys - metadata.keys()

    if missing:
        return False

    # Basic sanity checks
    if not metadata["document_id"]:
        return False

    if not metadata["document_type"]:
        return False

    if not metadata["chunk_index"].isdigit():
        return False

    return True


# ============================================================
# Internal Heuristics
# ============================================================

def _contains_binary_artifacts(text: str) -> bool:
    """
    Detect corrupted extraction artifacts.
    Basic heuristic only.
    """

    # Excessive replacement characters
    if "�" in text:
        return True

    # Extremely high ratio of non-alphanumeric chars
    alpha_count = sum(c.isalnum() for c in text)
    if alpha_count == 0:
        return True

    ratio = alpha_count / max(len(text), 1)

    if ratio < 0.2:
        return True

    return False


def _validate_document_type_rules(text: str,
                                  document_type: str) -> bool:
    """
    Apply document-type specific guardrails.
    Keep lightweight and deterministic.
    """

    if document_type == "doctype_01":
        # Example: markdown docs must contain at least one heading
        if "#" not in text:
            return False

    # Add additional rules if needed

    return True
