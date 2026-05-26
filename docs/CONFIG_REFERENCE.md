# Configuration Reference

Complete reference for all configurable parameters.

## Dataset Configuration

### Supported Formats

```python
# CSV Format (recommended)
{
    "format": "csv",
    "path": "datasets/raw/my_data.csv",
    "columns": ["input", "output"],
    "delimiter": ",",
    "encoding": "utf-8"
}

# Hugging Face Datasets
{
    "format": "huggingface",
    "dataset_id": "my_org/my_dataset",
    "split": "train"
}

# JSON Lines
{
    "format": "jsonl",
    "path": "datasets/raw/my_data.jsonl"
}
```

### Dataset Parameters

```python
CONFIG = {
    "dataset_path": "datasets/raw/mech_uspto_clean.csv",
    "test_size": 0.2,              # Test split (20%)
    "val_size": 0.1,               # Validation split (10% of train)
    "max_samples": None,           # Limit samples (None = all)
    "random_seed": 42,             # Reproducibility
    "shuffle": True,               # Shuffle before split
}
```

## Model Configuration

### Base Model Selection

```python
CONFIG = {
    # Small (fast, lower memory)
    "base_model": "google/flan-t5-small",

    # Base (recommended balance)
    "base_model": "google/flan-t5-base",

    # Large (slow, higher memory)
    "base_model": "google/flan-t5-large",

    # Extra Large (requires HPC)
    "base_model": "google/flan-t5-xl",
}
```

### LoRA Configuration

```python
CONFIG = {
    # LoRA Settings
    "lora_rank": 8,                 # Rank of decomposition (r)
    "lora_alpha": 16,               # Scaling factor (α)
    "lora_dropout": 0.1,            # Dropout in adapters
    "lora_bias": "none",            # Options: "none", "all", "lora_only"

    # Target Modules (where to apply LoRA)
    "lora_target_modules": [
        "q_proj",                   # Query projection
        "v_proj",                   # Value projection
        "k_proj",                   # Key projection (optional)
        "o_proj",                   # Output projection (optional)
        "wi",                       # Feed-forward up (optional)
        "wo",                       # Feed-forward down (optional)
    ],

    # Inference Mode
    "lora_inference_mode": True,    # Merge weights during inference
}
```

## Training Configuration

### Basic Parameters

```python
CONFIG = {
    # Training duration
    "num_epochs": 3,                # Number of epochs
    "max_steps": -1,                # Max training steps (-1 = no limit)
    "save_strategy": "epoch",       # Save per epoch/steps/no
    "eval_strategy": "epoch",       # Eval per epoch/steps/no
    "logging_steps": 100,           # Log every N steps

    # Batch settings
    "batch_size": 16,               # Training batch size
    "eval_batch_size": 32,          # Evaluation batch size
    "gradient_accumulation_steps": 2, # Effective batch = batch_size × steps

    # Sequence length
    "max_seq_length": 256,          # Max input sequence
    "max_target_length": 256,       # Max output sequence
}
```

### Optimization Settings

```python
CONFIG = {
    # Learning rate
    "learning_rate": 2e-4,          # Initial learning rate
    "warmup_steps": 500,            # Linear warmup steps
    "warmup_ratio": 0.1,            # Warmup as ratio of total

    # Optimizer
    "optim": "adamw_8bit",          # Options: adamw, adamw_8bit, adafactor
    "weight_decay": 0.01,           # L2 regularization
    "adam_beta1": 0.9,              # Adam β1
    "adam_beta2": 0.999,            # Adam β2
    "adam_epsilon": 1e-8,           # Adam ε

    # Learning rate scheduler
    "lr_scheduler_type": "cosine",  # Options: linear, cosine, polynomial
    "num_cycles": 0.5,              # Cosine cycles (for cosine scheduler)
    "power": 1.0,                   # Power (for polynomial scheduler)
}
```

### Gradient & Precision

```python
CONFIG = {
    # Gradient handling
    "gradient_checkpointing": True, # Reduces memory, slower
    "gradient_clipping": 1.0,       # Max norm for gradient clipping
    "max_grad_norm": 1.0,           # Alternative gradient clipping

    # Precision
    "fp16": True,                   # Half precision (faster, less memory)
    "bf16": False,                  # BFloat16 (newer GPUs)
    "mixed_precision": "fp16",      # Options: "no", "fp16", "bf16"

    # Stability
    "seed": 42,                     # Random seed for reproducibility
    "dataloader_drop_last": False,  # Drop incomplete last batch
    "dataloader_pin_memory": True,  # Pin memory for faster loading
}
```

### Evaluation & Saving

```python
CONFIG = {
    # Checkpointing
    "output_dir": "models/checkpoints/my_training",
    "overwrite_output_dir": False,
    "save_total_limit": 3,          # Keep last N checkpoints
    "save_strategy": "epoch",

    # Evaluation
    "eval_strategy": "epoch",
    "metric_for_best_model": "eval_loss",
    "greater_is_better": False,
    "eval_accumulation_steps": 8,

    # Early stopping
    "early_stopping_patience": 3,   # Stop after N bad evals
    "early_stopping_threshold": 0.0,

    # Logging
    "logging_dir": "logs/train",
    "logging_steps": 100,
    "log_level": "info",            # Options: debug, info, warning, error
}
```

## Inference Configuration

### Model Loading

```python
CONFIG = {
    # Model paths
    "base_model_path": "google/flan-t5-base",
    "adapter_path": "models/lora/mech_uspto_adapter",

    # Device
    "device": "cuda",               # Options: "cuda", "cpu", "mps"
    "device_map": "auto",           # Options: "auto", "cpu", "cuda:0"

    # Quantization (for efficiency)
    "load_in_8bit": False,          # Requires bitsandbytes
    "load_in_4bit": False,          # Requires bitsandbytes
    "bnb_4bit_compute_dtype": "float16",
}
```

### Generation Parameters

```python
CONFIG = {
    # Length
    "max_length": 256,              # Maximum output length
    "min_length": 1,                # Minimum output length

    # Decoding strategy
    "do_sample": False,             # Sampling vs greedy/beam
    "num_beams": 1,                 # Beam search width (1=greedy)
    "temperature": 1.0,             # Sampling temperature
    "top_k": 50,                    # Top-K filtering
    "top_p": 0.95,                  # Top-P (nucleus) filtering
    "repetition_penalty": 1.0,      # Penalize repeated tokens

    # Early stopping
    "early_stopping": True,
    "length_penalty": 1.0,

    # Output options
    "num_return_sequences": 1,      # Generate N sequences
    "output_scores": True,          # Return token scores
    "return_dict_in_generate": True,
}
```

### Decoding Strategies

```python
# Strategy 1: Greedy (fastest, lowest quality)
CONFIG = {
    "num_beams": 1,
    "do_sample": False,
}

# Strategy 2: Beam Search (balanced)
CONFIG = {
    "num_beams": 5,
    "do_sample": False,
    "early_stopping": True,
}

# Strategy 3: Sampling (diverse, unpredictable)
CONFIG = {
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.95,
}

# Strategy 4: Top-K Greedy (recommended)
CONFIG = {
    "num_beams": 1,
    "do_sample": False,
    "top_k": 50,
}
```

## Hardware Configuration

### GPU Settings

```python
CONFIG = {
    # Memory optimization
    "gradient_checkpointing": True,  # Reduces memory by ~50%
    "fp16": True,                   # Half precision
    "dataloader_num_workers": 4,    # Data loading parallelization

    # Batch sizing
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 32,
    "gradient_accumulation_steps": 2,
}
```

### Multi-GPU Settings

```python
CONFIG = {
    "multi_gpu": True,
    "gpu_devices": [0, 1, 2, 3],    # Device IDs
    "ddp_find_unused_parameters": False,
    "nproc_per_node": 4,            # Processes per node
}
```

### CPU-Only Settings

```python
CONFIG = {
    "device": "cpu",
    "per_device_train_batch_size": 2,   # Reduced for CPU
    "num_workers": 1,                   # Reduce parallelization
    "gradient_accumulation_steps": 8,   # Compensate smaller batches
}
```

## Data Processing Configuration

### Tokenizer Settings

```python
CONFIG = {
    "tokenizer_name": "google/flan-t5-base",
    "tokenizer_model": "models/lora/mech_uspto_adapter/spiece.model",

    # Tokenization options
    "use_fast": True,               # Use fast C++ tokenizer
    "trust_remote_code": False,
    "truncation": "longest_first",  # How to truncate
    "padding": "longest",           # How to pad
}
```

### Preprocessing Options

```python
CONFIG = {
    # Cleaning
    "remove_duplicates": True,
    "remove_invalid_smiles": True,
    "canonicalize_smiles": True,

    # Augmentation
    "augment_data": False,
    "augmentation_prob": 0.5,
    "num_augmentations": 5,

    # Normalization
    "normalize_smiles": True,
    "remove_salts": True,
    "remove_stereochemistry": False,
}
```

## Output Configuration

### Result Formats

```python
CONFIG = {
    # Output directory
    "output_dir": "outputs/results",

    # Formats to save
    "save_csv": True,
    "save_json": True,
    "save_parquet": False,
    "save_html": True,              # For reports

    # Content to save
    "save_scores": True,            # Include confidence scores
    "save_metadata": True,          # Save processing details
    "save_timing": True,            # Save inference time
}
```

## Example Configurations

### Quick Test

```python
CONFIG = {
    "num_epochs": 1,
    "batch_size": 32,
    "max_samples": 1000,
    "logging_steps": 10,
    "eval_strategy": "steps",
    "eval_steps": 100,
}
```

### Development

```python
CONFIG = {
    "num_epochs": 3,
    "batch_size": 16,
    "learning_rate": 2e-4,
    "gradient_accumulation_steps": 2,
    "logging_steps": 50,
    "save_strategy": "epoch",
}
```

### Production

```python
CONFIG = {
    "num_epochs": 5,
    "batch_size": 8,
    "gradient_accumulation_steps": 4,
    "learning_rate": 1e-4,
    "fp16": True,
    "gradient_checkpointing": True,
    "early_stopping_patience": 5,
}
```

### Memory-Constrained

```python
CONFIG = {
    "batch_size": 4,
    "gradient_accumulation_steps": 8,
    "gradient_checkpointing": True,
    "fp16": True,
    "load_in_8bit": True,
}
```

### Speed-Optimized

```python
CONFIG = {
    "batch_size": 64,
    "gradient_accumulation_steps": 1,
    "num_beams": 1,
    "do_sample": False,
    "num_workers": 8,
}
```

## Environment Variables

```bash
# GPU settings
export CUDA_VISIBLE_DEVICES=0,1,2,3    # GPU IDs to use
export CUDA_LAUNCH_BLOCKING=1          # Debug GPU issues

# Tokenizer parallelization
export TOKENIZERS_PARALLELISM=false    # Suppress warnings

# Memory settings
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Debugging
export PYTHONUNBUFFERED=1              # Real-time output
export TORCH_HOME=/path/to/cache       # Model cache location
```

## Parameter Tuning Guide

| Parameter     | If you need...      | Adjust to... | Impact              |
| ------------- | ------------------- | ------------ | ------------------- |
| Learning Rate | Faster convergence  | ↑ 1e-3       | May oscillate       |
| Learning Rate | Stable training     | ↓ 5e-5       | Slower learning     |
| Batch Size    | Fit in memory       | ↓ 8          | Slower/noisier      |
| Batch Size    | Faster training     | ↑ 64         | Needs memory        |
| LoRA Rank     | Faster training     | ↓ 4          | Less expressiveness |
| LoRA Rank     | Better quality      | ↑ 16         | Slower/more params  |
| Epochs        | Prevent overfitting | ↓ 2          | Underfitting risk   |
| Epochs        | Better convergence  | ↑ 5          | Overfitting risk    |

---

**Last Updated**: May 2024  
**Version**: 1.0
