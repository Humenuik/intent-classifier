# Intent Classifier for GSC Query Data

![Python Version](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-Internal-red)
![PRD Status](https://img.shields.io/badge/status-Alpha-orange)

An automated, transformer-based intent classification system designed for Google Search Console (GSC) data. It categorizes search queries into four primary user intents: **Informational**, **Navigational**, **Commercial**, and **Transactional**.

## 🚀 Key Features

- **Zero-shot Classification:** Uses the state-of-the-art `BART-MNLI` model for high-accuracy classification without custom training.
- **GPU-Optimized Batching:** Achieve 10x-20x speedup with native parallel processing on NVIDIA GPUs (CUDA support).
- **Multi-label Support:** Assign multiple intents to a single query with configurable confidence thresholds.
- **Smart Filtering:** Automatically handles GSC's multi-grain CSV structure by filtering for query-level data.
- **Production-Ready:** Includes comprehensive logging, retry logic with exponential backoff, and full type hinting.

---

## 🛠️ Quick Start

### 1. Installation

**Windows (Recommended):**
```bash
.venv\Scripts\activate
install.bat
```

**Manual Install (Linux/MacOS):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
```

### 2. Basic Usage

Process your GSC data with a single command:

```bash
python -m src.main --input data/my_queries.csv
```

The tool will generate `data/my_queries_classified.csv` with appended intent columns.

---

## 📊 Intent Categories

| Category | Description | Example Query |
|----------|-------------|---------------|
| **Informational** | User seeks knowledge or answers | "how to tie a tie" |
| **Navigational** | User seeks a specific website/page | "facebook login" |
| **Commercial** | User is researching products/services | "best budget laptops 2025" |
| **Transactional** | User is ready to take action/buy | "buy nike shoes online" |

---

## 📖 Documentation

For more detailed information, please refer to the following guides:

- **[Installation & Setup](README.md#installation)** - Get the project running.
- **[Usage Guide (docs/USAGE.md)](docs/USAGE.md)** - Detailed CLI flags, I/O formats, and config options.
- **[Developer Guide (docs/DEVELOPMENT.md)](docs/DEVELOPMENT.md)** - Architecture overview, how to extend the model, and testing.
- **[PRD (PRD.md)](PRD.md)** - Product requirements and project goals.
- **[Performance (PERFORMANCE.md)](PERFORMANCE.md)** - Benchmarks and optimization targets.

---

## ⚙️ Configuration

Customize the classifier by editing `config.yaml`:

```yaml
intent_classifier:
  model:
    device: "cuda"  # Set to "cpu" if no GPU is available
    batch_size: 1000 # Increase for faster GPU processing
  thresholds:
    commercial: 0.45 # Adjust per-intent sensitivity
```

---

## 🧪 Testing

Maintain code quality by running the test suite:

```bash
pytest
```

---

## 🤝 Support & Contribution

- **Internal Use Only.**
- For bug reports or feature requests, please refer to the **[PRD](PRD.md)** or contact the SEO Data Team.
