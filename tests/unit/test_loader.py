"""
Unit tests for data loader.
"""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import QueryDataLoader


def test_loader_file_not_found():
    """Test loader with non-existent file."""
    loader = QueryDataLoader(Path("nonexistent.csv"))
    with pytest.raises(FileNotFoundError):
        loader.load()


def test_loader_empty_file():
    """Test loader with empty CSV."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        temp_path = Path(f.name)

    try:
        loader = QueryDataLoader(temp_path)
        with pytest.raises(pd.errors.EmptyDataError):
            loader.load()
    finally:
        temp_path.unlink()


def test_loader_missing_required_columns():
    """Test loader with CSV missing required GSC columns."""
    csv_content = "keyword,impressions\ntest,100\n"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        temp_path = Path(f.name)

    try:
        loader = QueryDataLoader(temp_path)
        with pytest.raises(ValueError, match="missing required GSC columns"):
            loader.load()
    finally:
        temp_path.unlink()


def test_loader_valid_gsc_data():
    """Test loader with valid GSC format CSV data."""
    csv_content = """date,query,page,country,device,clicks,impressions,average_rank,grain
2024-01-15,how to code,https://example.com,US,desktop,50,1000,4.2,query
2024-01-15,python tutorial,https://example.com,US,desktop,100,2000,3.5,query
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        temp_path = Path(f.name)

    try:
        loader = QueryDataLoader(temp_path)
        df = loader.load()

        assert len(df) == 2
        assert "query" in df.columns
        assert "grain" in df.columns
        assert loader.query_count == 2

        queries = loader.get_queries()
        assert len(queries) == 2
        assert "how to code" in queries
        assert "python tutorial" in queries
    finally:
        temp_path.unlink()


def test_loader_case_insensitive_columns():
    """Test loader handles uppercase column names."""
    csv_content = """DATE,QUERY,PAGE,COUNTRY,DEVICE,CLICKS,IMPRESSIONS,AVERAGE_RANK,GRAIN
2024-01-15,test query,https://example.com,US,desktop,100,1000,4.2,query
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        temp_path = Path(f.name)

    try:
        loader = QueryDataLoader(temp_path)
        df = loader.load()

        # All columns should be standardized to lowercase
        assert "query" in df.columns
        assert "grain" in df.columns
        assert "date" in df.columns
        assert len(df) == 1
    finally:
        temp_path.unlink()


def test_loader_removes_null_queries():
    """Test loader removes null/empty queries."""
    csv_content = """date,query,page,country,device,clicks,impressions,average_rank,grain
2024-01-15,valid query,https://example.com,US,desktop,100,1000,4.2,query
2024-01-15,,https://example.com,US,desktop,50,500,3.5,query
2024-01-15,  ,https://example.com,US,desktop,30,300,2.1,query
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        temp_path = Path(f.name)

    try:
        loader = QueryDataLoader(temp_path)
        df = loader.load()

        assert len(df) == 1  # only valid query remains
        assert df.iloc[0]["query"] == "valid query"
    finally:
        temp_path.unlink()


def test_loader_truncates_long_queries():
    """Test loader truncates queries longer than 500 chars."""
    long_query = "a" * 600
    csv_content = f"""date,query,page,country,device,clicks,impressions,average_rank,grain
2024-01-15,{long_query},https://example.com,US,desktop,100,1000,4.2,query
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(csv_content)
        temp_path = Path(f.name)

    try:
        loader = QueryDataLoader(temp_path)
        loader.load()

        queries = loader.get_queries()
        assert len(queries[0]) == 500
    finally:
        temp_path.unlink()
