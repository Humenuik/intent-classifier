# Developer Guide: Intent Classifier Architecture & Extension

This document provides technical guidance for developers who want to maintain, extend, or contribute to the Intent Classifier project.

## Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [Project Structure](#project-structure)
3. [Core Components](#core-components)
4. [How to Extend](#how-to-extend)
5. [Testing Strategy](#testing-strategy)
6. [Coding Standards](#coding-standards)

---

## Architecture Overview

The Intent Classifier is a transformer-based, zero-shot classification system. It is designed around the principles of **Dependency Injection**, **Single Responsibility**, and **GPU-first Batch Processing**.

### High-Level Data Flow:
```
Loader (data filtering) -> Processor (batch orchestration) -> Model (inference) -> Writer (CSV export)
```

---

## Project Structure

```
src/
  ├── classifier/     # Core logic for classification
  │   ├── intents.py  # Definitions of categories (Enum)
  │   ├── model.py    # Transformer/Pipeline implementation
  │   └── processor.py# Metrics and Batch logic
  ├── data/           # Data I/O handling
  │   ├── loader.py   # Reading GSC CSVs with grain filtering
  │   └── writer.py   # Appending results to CSVs
  ├── config/         # Configuration management
  │   └── settings.py # Pydantic-based settings validation
  ├── utils/          # Shared utilities (Retry logic, etc.)
  └── main.py         # Entry point and CLI orchestration
```

---

## Core Components

### 1. The Classifier (`src/classifier/model.py`)
Uses HuggingFace `pipeline` for zero-shot classification. It is optimized for GPU by sending entire lists of queries to the pipeline instead of individual calls.
- **Hypothesis Template:** Each intent category has its own descriptive hypothesis sentence (defined in `intents.py`).

### 2. The Processor (`src/classifier/processor.py`)
Handles batch orchestration and metrics tracking. It manages confidence thresholds and converts raw model outputs into structured dictionaries.

### 3. The Loader (`src/data/loader.py`)
Specifically handles GSC data. Its primary role is to filter out any row that is NOT `grain='query'`.

---

## How to Extend

### Adding a New Intent Category
1. Open `src/classifier/intents.py`.
2. Add a new member to the `IntentType` enum.
3. Update the `description` and `hypothesis` properties for the new member.
4. Add a default threshold in `get_default_thresholds()`.

### Swapping the Model
Update the `config.yaml`:
```yaml
intent_classifier:
  model:
    type: "new-model-id" # e.g., "MoritzLaurer/DeBERTa-v3-base-mnli-xnli"
```

---

## Testing Strategy

The project uses `pytest` for testing.

### Running Tests:
```bash
# All tests
pytest

# With coverage
pytest --cov=src --cov-report=html
```

### Coverage Goals:
- **Unit Tests:** All core logic in `classifier/` and `data/` should have unit tests.
- **Integration Tests:** End-to-end processing of a sample CSV should be verified.

---

## Coding Standards

1. **Type Hints:** Required for all function signatures and complex variables.
2. **Docstrings:** Use Google-style docstrings for all classes and functions.
3. **PEP 8:** Follow standard Python formatting (Black/Flake8 are recommended).
4. **SOLID:** Maintain single responsibility; keep classes small and focused.
