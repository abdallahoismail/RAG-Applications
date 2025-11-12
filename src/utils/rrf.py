"""
Reciprocal Rank Fusion (RRF) Module

Implements Reciprocal Rank Fusion algorithm to combine results from multiple
ranking systems (e.g., BM25 and semantic search).

RRF Formula:
    Score(d) = sum over all rankers r of: 1 / (k + rank_r(d))

where:
- d is a document
- rank_r(d) is the rank of document d in ranker r's results
- k is a constant (typically 60) to control the impact of rank position
"""

import logging
from typing import List, Dict, Any
from src.exceptions import ValidationError

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    *result_lists: List[int],
    top_k: int = 5,
    k: int = 60
) -> List[int]:
    """
    Fuse rankings from multiple retrieval systems using Reciprocal Rank Fusion.

    The RRF algorithm combines multiple ranked lists by assigning each document
    a score based on its rank in each list. Documents appearing highly ranked
    in multiple lists receive higher combined scores.

    Args:
        *result_lists: Variable number of result lists (each is a list of document indices)
        top_k: Number of top results to return after fusion (default: 5)
        k: RRF constant for score calculation (default: 60)
           Higher values reduce the difference between ranks

    Returns:
        List of document indices sorted by RRF score (highest first)

    Raises:
        ValidationError: If inputs are invalid

    Example:
        >>> semantic_results = [10, 20, 30, 40, 50]
        >>> bm25_results = [20, 10, 60, 30, 70]
        >>> fused = reciprocal_rank_fusion(semantic_results, bm25_results, top_k=3)
        >>> print(fused)  # [10, 20, 30] - documents ranked highly in both lists
    """
    if not result_lists:
        raise ValidationError("At least one result list is required")

    if top_k <= 0:
        raise ValidationError(f"top_k must be positive, got {top_k}")

    if k < 0:
        raise ValidationError(f"k must be non-negative, got {k}")

    # Validate all inputs are lists
    for i, lst in enumerate(result_lists):
        if not isinstance(lst, list):
            raise ValidationError(f"Result list {i} must be a list, got {type(lst)}")

    try:
        # Dictionary to store RRF scores for each document
        rrf_scores: Dict[int, float] = {}

        # Process each result list
        for result_list in result_lists:
            # Calculate RRF score for each document in this list
            for rank, doc_id in enumerate(result_list, start=1):
                # Initialize score if first time seeing this document
                if doc_id not in rrf_scores:
                    rrf_scores[doc_id] = 0.0

                # Add RRF contribution from this ranker
                # Formula: 1 / (k + rank)
                rrf_scores[doc_id] += 1.0 / (k + rank)

        # Sort documents by RRF score (highest first)
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        # Extract top-k document IDs
        top_k_indices = [int(doc_id) for doc_id, score in sorted_docs[:top_k]]

        logger.info(
            f"RRF fusion: Combined {len(result_lists)} lists, "
            f"found {len(rrf_scores)} unique documents, "
            f"returning top {len(top_k_indices)}"
        )

        return top_k_indices

    except ValidationError:
        raise
    except Exception as e:
        logger.error(f"RRF fusion failed: {e}")
        raise ValidationError(f"RRF fusion failed: {str(e)}") from e


def reciprocal_rank_fusion_with_scores(
    *result_lists: List[int],
    top_k: int = 5,
    k: int = 60
) -> List[Dict[str, Any]]:
    """
    Same as reciprocal_rank_fusion but also returns RRF scores.

    Args:
        *result_lists: Variable number of result lists
        top_k: Number of top results to return
        k: RRF constant

    Returns:
        List of dictionaries with 'doc_id' and 'rrf_score' keys

    Example:
        >>> results = reciprocal_rank_fusion_with_scores([1, 2, 3], [2, 1, 4], top_k=3)
        >>> print(results)
        [{'doc_id': 1, 'rrf_score': 0.032}, {'doc_id': 2, 'rrf_score': 0.031}, ...]
    """
    if not result_lists:
        raise ValidationError("At least one result list is required")

    if top_k <= 0:
        raise ValidationError(f"top_k must be positive, got {top_k}")

    try:
        rrf_scores: Dict[int, float] = {}

        for result_list in result_lists:
            for rank, doc_id in enumerate(result_list, start=1):
                if doc_id not in rrf_scores:
                    rrf_scores[doc_id] = 0.0
                rrf_scores[doc_id] += 1.0 / (k + rank)

        # Sort and return with scores
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        results = [
            {"doc_id": int(doc_id), "rrf_score": float(score)}
            for doc_id, score in sorted_docs[:top_k]
        ]

        return results

    except ValidationError:
        raise
    except Exception as e:
        logger.error(f"RRF fusion with scores failed: {e}")
        raise ValidationError(f"RRF fusion with scores failed: {str(e)}") from e


# Example usage and testing
if __name__ == "__main__":
    # Example: Combining semantic search and BM25 results
    semantic_results = [10, 20, 30, 40, 50]
    bm25_results = [20, 10, 60, 30, 70]

    print("Semantic Search Results:", semantic_results)
    print("BM25 Results:", bm25_results)

    # Basic RRF
    fused_results = reciprocal_rank_fusion(
        semantic_results,
        bm25_results,
        top_k=5,
        k=60
    )
    print("\nFused Results (RRF):", fused_results)

    # RRF with scores
    fused_with_scores = reciprocal_rank_fusion_with_scores(
        semantic_results,
        bm25_results,
        top_k=5,
        k=60
    )
    print("\nFused Results with Scores:")
    for result in fused_with_scores:
        print(f"  Doc {result['doc_id']}: Score {result['rrf_score']:.4f}")

    # Example with three rankers
    print("\n--- Three Rankers Example ---")
    ranker1 = [1, 2, 3, 4, 5]
    ranker2 = [2, 1, 5, 3, 4]
    ranker3 = [3, 1, 2, 4, 5]

    fused_three = reciprocal_rank_fusion(ranker1, ranker2, ranker3, top_k=5)
    print("Three rankers fused:", fused_three)
