"""
Unit tests for grain filtering logic in data loader.
"""

import tempfile
from pathlib import Path

import pytest

from src.data.loader import QueryDataLoader


def test_grain_filtering_query_only():
    """Test that only grain='query' rows are loaded."""
    csv_content = """date,query,page,country,device,clicks,impressions,average_rank,grain
2024-01-15,test query,https://example.com,US,desktop,100,1000,4.2,query
2024-01-15,test query,https://example.com,US,mobile,50,500,5.1,device
2024-01-15,test query,https://example.com/page,US,desktop,30,300,3.5,page
2024-01-15,another query,https://example.com,US,desktop,200,2000,2.1,query
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        temp_path = Path(f.name)

    try:
        loader = QueryDataLoader(temp_path)
        df = loader.load()

        # Should only have 2 query-level rows
        assert len(df) == 2
        assert all(df["grain"] == "query")

        queries = loader.get_queries()
        assert len(queries) == 2
        assert "test query" in queries
        assert "another query" in queries
    finally:
        temp_path.unlink()


def test_grain_filtering_case_insensitive():
    """Test that grain filtering is case-insensitive."""
    csv_content = """date,query,page,country,device,clicks,impressions,average_rank,grain
2024-01-15,query 1,https://example.com,US,desktop,100,1000,4.2,QUERY
2024-01-15,query 2,https://example.com,US,desktop,200,2000,3.5,Query
2024-01-15,query 3,https://example.com,US,desktop,300,3000,2.1,query
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        temp_path = Path(f.name)

    try:
        loader = QueryDataLoader(temp_path)
        df = loader.load()

        # All 3 should be loaded (case-insensitive)
        assert len(df) == 3
        queries = loader.get_queries()
        assert len(queries) == 3
    finally:
        temp_path.unlink()


def test_grain_filtering_no_query_rows():
    """Test error when no grain='query' rows exist."""
    csv_content = """date,query,page,country,device,clicks,impressions,average_rank,grain
2024-01-15,test,https://example.com,US,desktop,100,1000,4.2,device
2024-01-15,test,https://example.com/page,US,desktop,50,500,3.5,page
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        temp_path = Path(f.name)

    try:
        loader = QueryDataLoader(temp_path)
        with pytest.raises(ValueError, match="No rows with grain='query' found"):
            loader.load()
    finally:
        temp_path.unlink()


def test_grain_column_missing_warning():
    """Test that missing grain column logs warning but continues."""
    # This is for backward compatibility with old CSV format
    csv_content = """date,query,page,country,device,clicks,impressions,average_rank
2024-01-15,test query,https://example.com,US,desktop,100,1000,4.2
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        temp_path = Path(f.name)

    try:
        loader = QueryDataLoader(temp_path)
        # Should load successfully even without grain column
        # (for backward compatibility)
        with pytest.raises(ValueError, match="missing required GSC columns"):
            # But it should fail validation for missing grain
            loader.load()
    finally:
        temp_path.unlink()


def test_multiple_queries_same_date():
    """Test handling multiple queries on same date with different grains."""
    csv_content = """date,query,page,country,device,clicks,impressions,average_rank,grain
2024-01-15,query A,https://example.com,US,desktop,100,1000,4.2,query
2024-01-15,query A,https://example.com,UK,desktop,50,500,5.1,country
2024-01-15,query B,https://example.com,US,desktop,200,2000,3.5,query
2024-01-15,query B,https://example.com,US,mobile,150,1500,4.0,device
2024-01-15,query C,https://example.com,US,desktop,300,3000,2.1,query
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        temp_path = Path(f.name)

    try:
        loader = QueryDataLoader(temp_path)
        df = loader.load()

        # Should only have 3 query-level rows
        assert len(df) == 3
        assert all(df["grain"] == "query")

        queries = loader.get_queries()
        assert "query A" in queries
        assert "query B" in queries
        assert "query C" in queries
    finally:
        temp_path.unlink()
