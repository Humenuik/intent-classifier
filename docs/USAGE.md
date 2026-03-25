# Usage Instructions: Intent Classifier for GSC

This guide provides detailed instructions on how to use the Intent Classifier CLI to process search query data from Google Search Console (GSC).

## Table of Contents
1. [CLI Commands](#cli-commands)
2. [Input Format Requirements](#input-format-requirements)
3. [Configuration Options](#configuration-options)
4. [Output Formats](#output-formats)
5. [Performance Tuning](#performance-tuning)
6. [Troubleshooting](#troubleshooting)

---

## CLI Commands

The tool is invoked as a Python module:

```bash
python -m src.main [OPTIONS]
```

### Options:

| Flag | Long Flag | Description | Default |
|------|-----------|-------------|---------|
| `-i` | `--input` | Path to the input CSV file | `data/data.csv` |
| `-o` | `--output`| Path to the output CSV file | `input_classified.csv` |
| `-c` | `--config`| Path to the configuration YAML file | `config.yaml` |
| | `--no-progress` | Disable the progress bar (useful for CI/CD) | `False` |

### Common Examples:

**Basic processing:**
```bash
python -m src.main --input data/my_queries.csv
```

**Specifying an output location:**
```bash
python -m src.main --input data/queries.csv --output results/intent_data.csv
```

**Using a custom configuration:**
```bash
python -m src.main --config config/production.yaml --input data/queries.csv
```

---

## Input Format Requirements

The Intent Classifier is specifically designed for Google Search Console (GSC) query exports.

### Required CSV Columns:
Your CSV file **must** contain the following columns:
- `date`: (YYYY-MM-DD)
- `query`: The search query text (what will be classified)
- `grain`: **Crucial.** Only rows where `grain='query'` will be processed.

### Other Recommended Columns (preserved in output):
- `page`, `country`, `device`, `clicks`, `impressions`, `average_rank`

### Automatic Grain Filtering:
GSC exports often include multiple aggregation levels (by query, by page, by device, etc.). To avoid redundant classification, the tool automatically filters for rows where `grain='query'`.

---

## Configuration Options

The `config.yaml` file controls the classification engine's behavior.

### 1. Model Configuration (`model`)
- `type`: HuggingFace model ID (Default: `facebook/bart-large-mnli`).
- `device`: `"cuda"` (for GPU) or `"cpu"`.
- `cache_dir`: Directory where model weights are stored.

### 2. Confidence Thresholds (`thresholds`)
Adjust these to control how "strict" the classification is. A label is only assigned if its confidence score (0-1) is higher than the threshold.
- `default`: fallback threshold (0.4)
- `informational`, `navigational`, `commercial`, `transactional`: per-intent thresholds.

### 3. Batch Processing (`batch_processing`)
- `batch_size`: Number of queries sent to the model at once.
    - **GPU:** 1000 - 2000 (Recommended)
    - **CPU:** 100 - 500

---

## Output Formats

The tool appends four columns to your original CSV:

1. `primary_intent`: The intent with the highest confidence score above the threshold.
2. `intent_labels`: A comma-separated list of ALL intents that met their thresholds.
3. `confidence_scores`: The corresponding scores for the labels.
4. `classification_timestamp`: The ISO 8601 timestamp of when it was processed.

---

## Performance Tuning

To achieve the target of **10,000 queries in < 5 minutes**:

1. **Use a GPU:** Set `device: "cuda"` in your config.
2. **Increase Batch Size:** On a modern GPU (8GB+ VRAM), set `batch_size: 1000` or higher.
3. **Minimize Logging:** For very large files, using `--no-progress` can slightly reduce overhead.

---

## Troubleshooting

### "CUDA device configured but not available"
You need to install the CUDA-enabled version of PyTorch:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu129
```

### "Model not found on HuggingFace Hub"
Check your internet connection or verify the `type` in `config.yaml` is a valid HuggingFace model ID (e.g., `facebook/bart-large-mnli`).

### "Memory Error (OOM)"
If your computer runs out of memory, reduce the `batch_size` in `config.yaml` to `100` or `50`.
