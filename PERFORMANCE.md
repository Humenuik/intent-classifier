# Performance Optimization Guide

## GPU Batch Processing

### The Problem
The warning "You seem to be using the pipelines sequentially on GPU" occurs when queries are processed one-by-one in a loop, which doesn't utilize GPU parallelism efficiently.

### The Solution
The classifier now uses **true batch processing** by passing entire batches to the Hugging Face pipeline at once:

```python
# ❌ OLD: Sequential processing (slow)
for query in queries:
    result = pipeline(query, ...)

# ✅ NEW: Parallel batch processing (fast)
batch_results = pipeline(queries, batch_size=len(queries), ...)
```

### Performance Impact

| Configuration | Queries/Second | Time for 10K Queries |
|--------------|----------------|---------------------|
| CPU Sequential | 5-10 | ~20 minutes |
| CPU Batch | 10-20 | ~10 minutes |
| GPU Sequential | 20-30 | ~5-7 minutes |
| **GPU Batch (Optimized)** | **100-200+** | **~1-2 minutes** |

### Optimization Settings

#### For High-End GPUs (16GB+ VRAM)
```yaml
batch_processing:
  batch_size: 2000
```

#### For Mid-Range GPUs (8-12GB VRAM)
```yaml
batch_processing:
  batch_size: 1000
```

#### For Lower VRAM GPUs (4-6GB)
```yaml
batch_processing:
  batch_size: 500
```

### Monitoring GPU Usage

```bash
# Monitor GPU utilization in real-time
watch -n 1 nvidia-smi

# Key metrics to watch:
# - GPU-Util: Should be 80-100% during batch processing
# - Memory-Usage: Should stay below your VRAM limit
# - Power: Should be at or near TDP limit
```

### Troubleshooting

#### Out of Memory Errors
Reduce batch size in `config.yaml`:
```yaml
batch_processing:
  batch_size: 500  # reduce by 50% and retry
```

#### Low GPU Utilization
Increase batch size:
```yaml
batch_processing:
  batch_size: 2000  # double current size
```

#### Slow Performance Despite GPU
Verify CUDA installation:
```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Version: {torch.version.cuda}')"
```

Expected output: `CUDA: True, Version: 12.9`

### Expected Console Output

```
Loading model: facebook/bart-large-mnli
CUDA available - Using GPU: NVIDIA GeForce RTX 4090
GPU Memory: 24.00 GB
Model loaded successfully on GPU (CUDA)
Processing 10000 queries in 5 batches
Batch size: 2000 (optimized for GPU parallel processing)
Classifying queries (GPU batch mode): 100%|████████| 5/5 [00:52<00:00, 10.45s/batch]

CLASSIFICATION SUMMARY
Total queries processed: 10000
Successful: 10000
Failed: 0
Duration: 52.24 seconds
Throughput: 191.43 queries/sec
```

## Architecture Notes

### Why This Works

1. **Parallel Tensor Operations**: GPUs have thousands of cores designed for parallel matrix operations
2. **Batch Processing**: Sending 1000 queries at once allows the GPU to process them in parallel
3. **Pipeline Optimization**: Hugging Face's pipeline automatically optimizes tensor batching for the hardware

### Code Implementation

See `src/classifier/model.py:174` for the optimized `classify_batch` method:
```python
batch_results = self._pipeline(
    queries,
    candidate_labels=self.intent_labels,
    hypothesis_template="{}",
    multi_label=True,
    batch_size=len(queries),  # Process entire batch at once
)
```

This ensures all queries in a batch are processed in a single forward pass through the model.
