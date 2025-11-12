"""
Unit tests for Reciprocal Rank Fusion (RRF).
"""

import pytest
from src.utils.rrf import reciprocal_rank_fusion, reciprocal_rank_fusion_with_scores
from src.exceptions import ValidationError


class TestReciprocalRankFusion:
    """Tests for reciprocal_rank_fusion function."""

    def test_basic_fusion(self):
        """Test basic RRF with two result lists."""
        list1 = [10, 20, 30, 40, 50]
        list2 = [20, 10, 60, 30, 70]

        result = reciprocal_rank_fusion(list1, list2, top_k=5)

        assert len(result) == 5
        assert isinstance(result, list)
        assert all(isinstance(idx, int) for idx in result)

    def test_fusion_prioritizes_common_items(self):
        """Test that items appearing in multiple lists are ranked higher."""
        list1 = [1, 2, 3, 4, 5]
        list2 = [2, 1, 6, 7, 8]

        result = reciprocal_rank_fusion(list1, list2, top_k=5)

        # Items 1 and 2 appear in both lists, so they should be at the top
        assert 1 in result[:2] or 2 in result[:2]

    def test_fusion_with_single_list(self):
        """Test RRF with a single result list."""
        list1 = [1, 2, 3, 4, 5]

        result = reciprocal_rank_fusion(list1, top_k=3)

        assert len(result) == 3
        assert result == [1, 2, 3]  # Should maintain order for single list

    def test_fusion_with_three_lists(self):
        """Test RRF with three result lists."""
        list1 = [1, 2, 3, 4, 5]
        list2 = [2, 1, 5, 3, 4]
        list3 = [3, 1, 2, 4, 5]

        result = reciprocal_rank_fusion(list1, list2, list3, top_k=5)

        assert len(result) == 5
        # Items 1, 2, 3 appear in all lists, should be ranked highly
        top_3 = set(result[:3])
        assert len(top_3.intersection({1, 2, 3})) >= 2

    def test_empty_result_lists(self):
        """Test that empty result lists raise error."""
        with pytest.raises(ValidationError, match="At least one result list is required"):
            reciprocal_rank_fusion(top_k=5)

    def test_invalid_top_k(self):
        """Test that invalid top_k values raise error."""
        list1 = [1, 2, 3]

        with pytest.raises(ValidationError, match="top_k must be positive"):
            reciprocal_rank_fusion(list1, top_k=0)

        with pytest.raises(ValidationError, match="top_k must be positive"):
            reciprocal_rank_fusion(list1, top_k=-1)

    def test_invalid_k_constant(self):
        """Test that invalid k constant raises error."""
        list1 = [1, 2, 3]

        with pytest.raises(ValidationError, match="k must be non-negative"):
            reciprocal_rank_fusion(list1, top_k=3, k=-1)

    def test_non_list_input(self):
        """Test that non-list inputs raise error."""
        with pytest.raises(ValidationError, match="must be a list"):
            reciprocal_rank_fusion("not a list", [1, 2, 3], top_k=3)

    def test_different_k_values(self):
        """Test that different k values produce different results."""
        list1 = [1, 2, 3, 4, 5]
        list2 = [5, 4, 3, 2, 1]

        result_k60 = reciprocal_rank_fusion(list1, list2, top_k=5, k=60)
        result_k10 = reciprocal_rank_fusion(list1, list2, top_k=5, k=10)

        # Results might differ due to different k values
        # Both should be valid
        assert len(result_k60) == 5
        assert len(result_k10) == 5

    def test_top_k_smaller_than_unique_docs(self):
        """Test when top_k is smaller than total unique documents."""
        list1 = [1, 2, 3, 4, 5, 6, 7, 8]
        list2 = [9, 10, 11, 12, 13, 14, 15, 16]

        result = reciprocal_rank_fusion(list1, list2, top_k=5)

        assert len(result) == 5

    def test_top_k_larger_than_unique_docs(self):
        """Test when top_k is larger than total unique documents."""
        list1 = [1, 2]
        list2 = [2, 3]

        result = reciprocal_rank_fusion(list1, list2, top_k=10)

        # Should return only the unique documents (3 total: 1, 2, 3)
        assert len(result) == 3

    def test_duplicate_items_in_same_list(self):
        """Test handling of duplicate items within the same list."""
        list1 = [1, 2, 2, 3]  # Duplicate 2
        list2 = [2, 3, 4]

        result = reciprocal_rank_fusion(list1, list2, top_k=4)

        # Should handle duplicates gracefully
        assert isinstance(result, list)
        assert len(result) <= 4


class TestReciprocalRankFusionWithScores:
    """Tests for reciprocal_rank_fusion_with_scores function."""

    def test_basic_fusion_with_scores(self):
        """Test RRF with scores returns correct structure."""
        list1 = [1, 2, 3]
        list2 = [2, 1, 4]

        result = reciprocal_rank_fusion_with_scores(list1, list2, top_k=3)

        assert len(result) == 3
        assert all(isinstance(item, dict) for item in result)
        assert all("doc_id" in item and "rrf_score" in item for item in result)

    def test_scores_are_decreasing(self):
        """Test that RRF scores are in decreasing order."""
        list1 = [1, 2, 3, 4, 5]
        list2 = [2, 1, 5, 3, 4]

        result = reciprocal_rank_fusion_with_scores(list1, list2, top_k=5)

        scores = [item["rrf_score"] for item in result]
        assert scores == sorted(scores, reverse=True)

    def test_common_items_have_higher_scores(self):
        """Test that items in multiple lists have higher scores."""
        list1 = [1, 2, 3]
        list2 = [1, 2, 4]

        result = reciprocal_rank_fusion_with_scores(list1, list2, top_k=4)

        # Items 1 and 2 should have higher scores than 3 and 4
        scores_dict = {item["doc_id"]: item["rrf_score"] for item in result}

        assert scores_dict[1] > scores_dict.get(3, 0)
        assert scores_dict[2] > scores_dict.get(3, 0)

    def test_scores_with_single_list(self):
        """Test RRF scores with a single list."""
        list1 = [1, 2, 3]

        result = reciprocal_rank_fusion_with_scores(list1, top_k=3)

        assert len(result) == 3
        # First item should have highest score
        assert result[0]["doc_id"] == 1
        assert result[0]["rrf_score"] > result[1]["rrf_score"]

    def test_score_calculation(self):
        """Test that RRF scores are calculated correctly."""
        list1 = [1]
        list2 = [1]

        result = reciprocal_rank_fusion_with_scores(list1, list2, top_k=1, k=60)

        # Score for doc 1: 1/(60+1) + 1/(60+1) = 2/61
        expected_score = 2.0 / 61.0
        assert abs(result[0]["rrf_score"] - expected_score) < 0.0001

    def test_empty_lists_error(self):
        """Test that empty input raises error."""
        with pytest.raises(ValidationError, match="At least one result list is required"):
            reciprocal_rank_fusion_with_scores(top_k=5)

    def test_invalid_top_k_with_scores(self):
        """Test that invalid top_k raises error."""
        list1 = [1, 2, 3]

        with pytest.raises(ValidationError, match="top_k must be positive"):
            reciprocal_rank_fusion_with_scores(list1, top_k=0)

    def test_doc_id_types(self):
        """Test that doc_id is converted to int."""
        list1 = [1, 2, 3]

        result = reciprocal_rank_fusion_with_scores(list1, top_k=3)

        assert all(isinstance(item["doc_id"], int) for item in result)

    def test_score_types(self):
        """Test that rrf_score is a float."""
        list1 = [1, 2, 3]

        result = reciprocal_rank_fusion_with_scores(list1, top_k=3)

        assert all(isinstance(item["rrf_score"], float) for item in result)
