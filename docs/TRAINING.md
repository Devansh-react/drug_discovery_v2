# Training Guide

Complete guide for training reaction prediction models.

## Before You Start

### Prerequisites

- GPU with 8+ GB VRAM (or CPU for slow training)
- Python environment set up (see QUICKSTART.md)
- Training dataset in CSV format

### Dataset Format

Your CSV should have two columns:

```
input,output
CCO,CC(C)O
CC(C)O,CCO
...
```

Place dataset in: `datasets/raw/your_dataset.csv`

## Training Workflow

### 1. Prepare Dataset

```python
# validate_data.py
import pandas as pd
from rdkit import Chem

# Load data
df = pd.read_csv('datasets/raw/your_dataset.csv')

# Validate SMILES
def is_valid_smiles(s):
    try:
        mol = Chem.MolFromSmiles(s)
        return mol is not None
    except:
        return False

df['input_valid'] = df['input'].apply(is_valid_smiles)
df['output_valid'] = df['output'].apply(is_valid_smiles)

# Check validity
print(f"Valid inputs: {df['input_valid'].sum()}/{len(df)}")
print(f"Valid outputs: {df['output_valid'].sum()}/{len(df)}")

# Save cleaned data
df_clean = df[df['input_valid'] & df['output_valid']]
df_clean[['input', 'output']].to_csv('datasets/raw/your_dataset_clean.csv', index=False)
```

### 2. Configure Training

Edit your training script's CONFIG dictionary:

```python
CONFIG = {
    # Model settings
    "base_model": "google/flan-t5-base",
    "adapter_path": "models/lora/my_adapter",

    # Dataset
    "dataset_path": "datasets/raw/your_dataset_clean.csv",
    "test_size": 0.2,
    "val_size": 0.1,

    # Training parameters
    "num_epochs": 3,
    "learning_rate": 2e-4,
    "batch_size": 16,
    "gradient_accumulation_steps": 2,
    "max_seq_length": 256,

    # LoRA settings
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.1,
    "lora_target_modules": ["q_proj", "v_proj"],

    # Output
    "output_dir": "models/checkpoints/my_training",
    "save_strategy": "epoch",
    "eval_strategy": "epoch",
    "logging_steps": 100,

    # Hardware
    "device": "cuda",
    "mixed_precision": "fp16",
    "seed": 42,
}
```

### 3. Run Training (Local)

```bash
cd scripts/training

# Simple training
python train_mech_uspto.py

# With output redirection
python train_mech_uspto.py 2>&1 | tee training.log

# Monitor with watch (Linux)
watch -n 5 'tail -20 training.log'
```

### 4. Run Training (HPC with PBS)

#### Update PBS Script

Edit `pbs/train_mech_uspto_31k.pbs`:

```bash
#!/bin/bash
#PBS -N my_training_job
#PBS -q workq
#PBS -l select=1:ncpus=32:ngpus=1
#PBS -l walltime=48:00:00
#PBS -j oe

cd /path/to/drug_discovery_v2

source /apps/compilers/anaconda3/etc/profile.d/conda.sh
conda activate reactiont5

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0  # Set to your GPU

python3 -u scripts/training/train_mech_uspto_31k.py \
> logs/train/mech_uspto_31k_train.log 2>&1
```

#### Submit Job

```bash
# Submit
qsub pbs/train_mech_uspto_31k.pbs

# Check status
qstat -a

# Get job ID and check details
qstat -f <JOB_ID>

# Cancel job if needed
qdel <JOB_ID>
```

#### Monitor Training

```bash
# Real-time log
tail -f logs/train/mech_uspto_31k_train.log

# Check GPU usage (if available on compute node)
ssh <compute_node> nvidia-smi
```

## Training Configurations

### Quick Training (30 min)

```python
CONFIG = {
    "num_epochs": 1,
    "batch_size": 32,
    "learning_rate": 5e-4,
    "logging_steps": 50,
}
```

### Balanced Training (4 hours)

```python
CONFIG = {
    "num_epochs": 3,
    "batch_size": 16,
    "learning_rate": 2e-4,
    "gradient_accumulation_steps": 2,
    "logging_steps": 100,
}
```

### Production Training (12+ hours)

```python
CONFIG = {
    "num_epochs": 5,
    "batch_size": 8,
    "learning_rate": 1e-4,
    "gradient_accumulation_steps": 4,
    "logging_steps": 50,
}
```

## Monitoring Training

### Key Metrics to Watch

1. **Training Loss**: Should decrease steadily
   - Good: ~3.0 → 1.5 → 0.8
   - Bad: Plateaus or increases

2. **Validation Loss**: Should follow training loss
   - Good: Similar trend to training loss
   - Warning: Diverges from training loss (overfitting)

3. **Learning Rate**: Should decrease with schedule
   - Good: Follows cosine annealing schedule
   - Bad: Stays constant (scheduler issue)

4. **GPU Memory**: Should stabilize
   - Good: ~8-14 GB for batch 16
   - Bad: Keeps increasing (memory leak)

### Using TensorBoard

```bash
# Install tensorboard
pip install tensorboard

# Run tensorboard
tensorboard --logdir=models/checkpoints/my_training/runs

# Open browser: http://localhost:6006
```

## Checkpointing & Recovery

### Automatic Checkpoints

Saved to: `models/checkpoints/my_training/checkpoint-XXX/`

Structure:

```
checkpoint-500/
├── adapter_config.json
├── adapter_model.safetensors
├── training_args.bin
├── trainer_state.json
└── optimizer.pt
```

### Resume Training

```python
CONFIG = {
    "resume_from_checkpoint": "models/checkpoints/my_training/checkpoint-1000",
    # ... rest of config
}
```

## Evaluation During Training

### Validation Metrics

Computed every epoch:

- **BLEU Score**: N-gram overlap
- **ROUGE Score**: Recall metrics
- **Exact Match**: Perfect predictions
- **Perplexity**: Model confidence

### Best Model Selection

```
Best model checkpoint: checkpoint-1234
Best eval loss: 0.85
Best eval BLEU: 0.42
```

## Advanced Training Techniques

### 1. Learning Rate Scheduling

```python
from torch.optim.lr_scheduler import CosineAnnealingLR

scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
```

### 2. Gradient Clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### 3. Mixed Precision Training

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
    loss = model(batch)
scaler.scale(loss).backward()
```

### 4. Early Stopping

```python
if val_loss > best_val_loss:
    patience_counter += 1
    if patience_counter >= patience:
        print("Early stopping triggered!")
        break
else:
    patience_counter = 0
    best_val_loss = val_loss
```

## Troubleshooting Training

| Issue                  | Solution                                                |
| ---------------------- | ------------------------------------------------------- |
| CUDA out of memory     | Reduce batch size (8→4) or enable gradient accumulation |
| Very slow training     | Use mixed precision (fp16) or larger batch size         |
| Loss not decreasing    | Check learning rate (try 1e-4, 5e-5, 1e-3)              |
| Model diverging        | Reduce learning rate or add gradient clipping           |
| Training stuck         | Check data loading, validate dataset format             |
| Checkpoints not saving | Verify `output_dir` permissions                         |

## Post-Training

### 1. Evaluate on Test Set

```bash
# Run evaluation script
python scripts/inference/predict.py \
  --model_path models/checkpoints/my_training/checkpoint-best \
  --test_file datasets/raw/test_data.csv \
  --output outputs/results/test_evaluation.csv
```

### 2. Compare Models

```bash
# Run both models on same test set
# Compare outputs
# Analyze error cases
```

### 3. Deploy Model

```bash
# Copy to production location
cp -r models/checkpoints/my_training/checkpoint-best models/lora/my_adapter

# Test inference
python scripts/inference/predict.py \
  --adapter models/lora/my_adapter \
  --input "CCO"
```

## Performance Tips

| Situation            | Recommendation                                      |
| -------------------- | --------------------------------------------------- |
| Limited GPU memory   | Use lower batch size (8 or 4)                       |
| Want faster training | Increase batch size (32) with gradient accumulation |
| Need better accuracy | Train longer, use lower learning rate               |
| Training oscillates  | Reduce learning rate or increase batch size         |

## Example: Full Training Pipeline

```bash
# 1. Prepare data
python validate_data.py

# 2. Configure training (edit CONFIG in script)
# 3. Run training
python scripts/training/train_mech_uspto.py

# 4. Monitor logs
tail -f logs/train/mech_uspto_train.log

# 5. Once complete, evaluate
python scripts/inference/predict.py \
  --model_path models/checkpoints/mech_uspto/checkpoint-best \
  --test_file datasets/raw/test_set.csv \
  --output outputs/results/eval.csv

# 6. Deploy best model
cp -r models/checkpoints/mech_uspto/checkpoint-best \
    models/lora/mech_uspto_adapter_v2
```

---

**Last Updated**: May 2024  
**Version**: 1.0
