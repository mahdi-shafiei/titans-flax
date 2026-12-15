# Titans: Learning to Memorize at Test Time

[![CI](https://github.com/mahdi-shafiei/titans-flax/actions/workflows/ci.yml/badge.svg)](https://github.com/mahdi-shafiei/titans-flax/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/titans-flax/badge/?version=latest)](https://titans-flax.readthedocs.io/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![JAX](https://img.shields.io/badge/JAX-compatible-green.svg)](https://jax.readthedocs.io/)
[![Flax NNX](https://img.shields.io/badge/Flax-NNX-orange.svg)](https://flax.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with pyright](https://microsoft.github.io/pyright/img/pyright_badge.svg)](https://microsoft.github.io/pyright/)

A complete implementation of the **Titans** architecture from the paper *"Titans: Learning to Memorize at Test Time"* using the Flax NNX framework. This implementation provides neural long-term memory that learns and adapts during inference, enabling models to handle extremely long sequences and perform test-time adaptation.

## 🚀 Key Features

- **🧠 Neural Long-term Memory**: Deep neural networks that adapt during inference using gradient descent with momentum and weight decay
- **🏗️ Four Architecture Variants**: MAC, MAG, MAL, and LMM variants for different use cases
- **📈 Test-time Learning**: Models continue learning and adapting during inference
- **🔧 Production Ready**: Full training, optimization, and deployment utilities
- **📊 Research Tools**: Complete suite for reproducing paper results and conducting experiments
- **⚡ Performance Optimized**: Memory-efficient implementations with gradient checkpointing and quantization support

## 📊 Architecture Variants

| Variant | Description | Best For |
|---------|-------------|----------|
| **MAC** | Memory as Context | Very long sequences (2M+ tokens) |
| **MAG** | Memory as Gate | Balanced efficiency and effectiveness |
| **MAL** | Memory as Layer | Fast training and simple architecture |
| **LMM** | Long-term Memory Module | Pure memory without attention |

## 🛠️ Installation

### Requirements

- Python 3.11.5+
- JAX 0.6.1+
- Flax 0.12.0+
- Optax 0.1.7+
- tiktoken 0.9.0+ (for tokenization)

### Install from Source

```bash
git clone https://github.com/mahdi-shafiei/titans-flax.git
cd titans-flax
pip install -e .
```

### Development Installation

```bash
git clone https://github.com/mahdi-shafiei/titans-flax.git
cd titans-flax
pip install -e ".[dev,research]"
pre-commit install
```

### GPU Support

```bash
pip install -e ".[gpu]"  # For CUDA
pip install -e ".[tpu]"  # For TPU
```

## ⚡ Quick Start

### Basic Usage

```python
import jax.numpy as jnp
from titans import create_titans_model

# Create a Titans model
model = create_titans_model(
    variant="mac",      # Choose: "mac", "mag", "mal", "lmm"
    d_model=128,
    seed=42
)

# Process input with test-time adaptation
x = jnp.ones((2, 64, 128))  # (batch, seq_len, d_model)
output = model(x, deterministic=False)  # Enable memory updates

print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")
```

### Test-Time Adaptation

```python
import jax
import jax.numpy as jnp
from titans import create_titans_model

# Create model
model = create_titans_model(variant="mac", d_model=128, seed=42)
x = jnp.ones((2, 64, 128))

# Reset memory for new sequence
model.reset_memory()

# Process related sequences - memory adapts automatically
for i in range(5):
    x_variant = x + 0.1 * jax.random.normal(jax.random.key(i), x.shape)
    output = model(x_variant, deterministic=False)

    # Check memory evolution
    memory_state = model.get_memory_state()
    if memory_state:
        memory_magnitude = sum(float(jnp.sum(jnp.abs(w))) for w in memory_state.weights)
        print(f"Step {i+1}: Memory magnitude = {memory_magnitude:.4f}")
```

### Configuration Management

```python
from titans import get_config, create_config_for_task

# Use predefined configurations
config = get_config("long_context")  # Options: small, medium, large, long_context, efficient

# Create task-specific configuration
config = create_config_for_task("language_modeling", model_size="medium")

# Customize configuration
config.memory.memory_depth = 4
config.attention.window_size = 512
config.training.learning_rate = 1e-4
```

## 🎯 Complete Example: Language Modeling

```python
import jax
from titans import create_config_for_task, create_titans_model

# Create a configuration for language modeling
config = create_config_for_task("language_modeling", "medium")

# Create Titans model for language modeling
model = create_titans_model(
    variant=config.variant,
    d_model=config.architecture.d_model,
    num_heads=config.attention.num_heads,
    memory_depth=config.memory.memory_depth,
    seed=42
)

# Example: Process text embeddings (you would typically use a tokenizer)
batch_size, seq_len = 2, 128

# Simulate token embeddings
embeddings = jax.random.normal(
    jax.random.key(42),
    (batch_size, seq_len, config.architecture.d_model),
)

# Process through Titans with test-time adaptation
output = model(embeddings, deterministic=False)  # Enable memory adaptation

print(f"Input shape: {embeddings.shape}")
print(f"Output shape: {output.shape}")
print(f"Memory norm: {model.get_memory_norm():.4f}")

# For a complete language modeling implementation, see examples/language_modeling_app.py
```

### 📜 Working with Real Datasets

The `examples/language_modeling_app.py` includes real dataset integration:

```bash
# Uses tiktoken (from tiktoken import get_encoding) for GPT-2 BPE tokenization
# and Shakespeare's complete sonnets in examples/data/shakespeare.txt
# (automatically parsed and split into training/validation sets).
python examples/language_modeling_app.py
```

**Features:**
- ✅ **Proper Tokenization**: Uses `tiktoken` with GPT-2 BPE encoding
- ✅ **Real Dataset**: Shakespeare's complete sonnets (2,469 lines)
- ✅ **Automatic Preprocessing**: Text parsing and train/validation splits
- ✅ **Memory Adaptation**: Neural memory adapts during training and inference

**Note:** The small demo model generates simple text for demonstration purposes. For production-quality text generation, use larger models with more training data and longer training times.

## 📈 Performance Benchmarking

<!-- skip: next -->
```python
from titans import TitansBenchmark

# Create benchmark suite
benchmark = TitansBenchmark()

# Compare variants individually (recommended approach)
results = {}
for variant in ["mac", "mag", "mal", "lmm"]:
    try:
        result = benchmark.compare_variants(
            variants=[variant],  # Test one variant at a time
            seq_len=128,
            batch_size=2
        )
        results[variant] = result[variant]
        print(f"✅ {variant.upper()} variant benchmarked successfully")
    except Exception as e:
        print(f"⚠️ {variant.upper()} variant failed: {e}")

# Analyze scaling behavior
scaling_results = benchmark.scaling_analysis(
    variant="mac",
    sequence_lengths=[64, 128, 256, 512]
)

# Save results for later analysis
benchmark.save_results(results, "variant_comparison.json")
benchmark.save_results(scaling_results, "scaling_analysis.json")

print(f"Benchmarked {len(results)} variants successfully")
```

**Note**: Some benchmark features may have configuration dependencies. For production use, test individual variants separately as shown above.

## 🔬 Research and Reproduction

Reproduce experiments from the original paper using the `paper_reproduction` suite:

<!-- skip: next -->
```python
from paper_reproduction import (
    AblationStudyExperiment,
    FullPaperReproduction,
    NeedleInHaystackExperiment,
    ScalingAnalysisExperiment,
)

# Run individual paper experiments
needle_results = NeedleInHaystackExperiment().run()
scaling_results = ScalingAnalysisExperiment().run()
ablation_results = AblationStudyExperiment().run()

# Or run the full reproduction suite
reproduction = FullPaperReproduction()
all_results = reproduction.run_full_reproduction()
```

You can also invoke the suite from the command line:

```bash
python -m paper_reproduction.paper_reproduction --mode validate
python -m paper_reproduction.paper_reproduction --mode core
```

## 🚄 Training and Fine-tuning

### Basic Training

<!-- skip: next -->
```python
from pathlib import Path
from titans import TitansTrainer, create_synthetic_dataset

# Create model and datasets
model = create_titans_model("mac", d_model=256)
train_dataset = create_synthetic_dataset(batch_size=8, seq_len=512, d_model=256, num_batches=1000)
val_dataset = create_synthetic_dataset(batch_size=8, seq_len=512, d_model=256, num_batches=100)

# Create trainer with checkpointing
trainer = TitansTrainer(
    model=model,
    config=config,
    train_dataset=train_dataset,
    val_dataset=val_dataset,
    checkpoint_dir=Path("checkpoints"),
    use_wandb=True  # Optional: Weights & Biases logging
)

# Train model
summary = trainer.train(num_epochs=10)
```

### Advanced Training Features

<!-- skip: next -->
```python
# Resume from checkpoint
trainer.resume_from_checkpoint(step=5000)

# Custom learning rate schedule
from titans.training import LearningRateScheduler

lr_schedule = LearningRateScheduler.cosine_decay_with_warmup(
    init_lr=0.0,
    max_lr=1e-3,
    warmup_steps=1000,
    decay_steps=10000
)

# Gradient checkpointing for memory efficiency
from titans.optimization_utilities import GradientCheckpointing

checkpointed_model = GradientCheckpointing.create_checkpointed_model(
    model, _checkpoint_every_n_layers=2
)
```

## 💾 Model Management

### Saving and Loading

<!-- skip: next -->
```python
from titans import TitansCheckpoint, ModelExporter

# Save complete checkpoint
checkpoint_manager = TitansCheckpoint("./checkpoints")
checkpoint_manager.save_model(model, step=1000, config=config, metrics={"loss": 0.5})

# Load checkpoint
loaded_model, loaded_config, metadata = checkpoint_manager.load_model(step=1000)

# Export for inference
ModelExporter.export_for_inference(
    model,
    output_path="./exported_model",
    sample_input_shape=(1, 512, 256)
)

# Load exported model
exported_model = ModelExporter.load_for_inference("./exported_model", rngs)
```

### Memory State Management

<!-- skip: next -->
```python
from titans import MemoryStateManager

# Save/load memory states separately
memory_manager = MemoryStateManager("./memory_states")

# Save adapted memory state
memory_state = model.get_memory_state()
memory_manager.save_memory_state(memory_state, "domain_adapted", metadata={"domain": "biomedical"})

# Load and compare memory states
loaded_state, metadata = memory_manager.load_memory_state("domain_adapted")
comparison = memory_manager.compare_memory_states("baseline", "domain_adapted")
```

## ⚡ Performance Optimization

### Memory Optimization

<!-- skip: next -->
```python
from titans.optimization_utilities import MemoryOptimizer

# Analyze memory usage
profile = MemoryOptimizer.estimate_memory_usage(model, batch_size=4, seq_len=1024)
print(profile)

# Create memory-efficient model
optimized_model = MemoryOptimizer.create_memory_efficient_model(
    config,
    memory_budget_mb=1000,  # 1GB budget
    target_seq_len=2048
)

# Optimize chunk size for MAC variant
optimal_chunk = MemoryOptimizer.optimize_chunk_size(
    model, target_memory_mb=500, seq_len=4096
)
```

### Inference Optimization

<!-- skip: next -->
```python
from titans.optimization_utilities import InferenceOptimizer

# Compile for fast inference
compiled_fn = InferenceOptimizer.compile_for_inference(
    model, sample_input_shape=(1, 512, 256)
)

# Create streaming inference for long sequences
streaming_fn = InferenceOptimizer.create_streaming_inference(
    model, chunk_size=512
)

# Process very long sequence
long_input = jnp.ones((1, 10000, 256))
output = streaming_fn(long_input, reset_memory=True)
```

### Quantization and Mixed Precision

<!-- skip: next -->
```python
from titans.optimization_utilities import QuantizationUtils

# Apply INT8 quantization
quantized_model = QuantizationUtils.quantize_to_int8(model)

# Mixed precision training
mixed_precision_model = QuantizationUtils.mixed_precision_conversion(model, _use_fp16=True)
```

## 📊 Performance Analysis

### Thorough Profiling

<!-- skip: next -->
```python
from titans.optimization_utilities import PerformanceProfiler

profiler = PerformanceProfiler()

# Profile single model
profile = profiler.profile_model(model, input_shape=(2, 256, 128))

# Compare all variants
comparison = profiler.compare_variants(
    variants=["mac", "mag", "mal", "lmm"],
    input_shape=(2, 256, 128)
)
```

### Memory Analysis

<!-- skip: next -->
```python
import jax
import jax.numpy as jnp

# Track memory evolution during processing
memory_magnitudes = []
model.reset_memory()

for i in range(10):
    x = jax.random.normal(jax.random.key(i), (1, 64, 256))
    _ = model(x, deterministic=False)

    memory_state = model.get_memory_state()
    if memory_state:
        magnitude = sum(float(jnp.sum(jnp.abs(w))) for w in memory_state.weights)
        memory_magnitudes.append(magnitude)

# Analyze memory capacity and growth
print(f"Memory growth rate: {(memory_magnitudes[-1] - memory_magnitudes[0]) / len(memory_magnitudes):.6f}")
```

## 🧪 Testing

Run the full test suite:

```bash
# Run all tests
pytest tests/

# Run specific test modules
pytest tests/test_core.py                 # Core model and variants
pytest tests/test_neural_memory.py        # Neural long-term memory
pytest tests/test_attention_modules.py    # Attention modules

# Generate coverage report
pytest tests/ --cov=titans --cov-report=html
```

## 🧹 Cleanup

Clean up generated artifacts and temporary files:

```bash
# Clean build artifacts and caches
make clean

# Clean generated artifacts (checkpoints, outputs, etc.)
make clean-artifacts

# Clean everything (build + artifacts)
make clean-all

# Manual cleanup of specific artifacts
rm -rf language_model_checkpoints/ titans_demo_output/
```

All generated files are automatically ignored by `.gitignore` and won't be committed to version control.

## 💡 Development Tips

### Shell Commands with Version Specifiers

When installing packages with version specifiers, always quote them to prevent shell parsing issues:

```bash
# ✅ Correct - prevents shell redirection artifacts
pip install 'tiktoken>=0.9.0'
pip install "package>=1.0.0"

# ❌ Avoid - may create unwanted files in some environments
pip install tiktoken>=0.9.0
```

This prevents shells from misinterpreting `>=` as redirection operators.

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](https://github.com/mahdi-shafiei/titans-flax/blob/main/CONTRIBUTING.md) for details.

### Development Setup

```bash
git clone https://github.com/mahdi-shafiei/titans-flax.git
cd titans-flax
pip install -e ".[dev]"
pre-commit install
```

### Code Quality

```bash
# Format code
ruff format titans/
ruff format --check titans/

# Linting
ruff check titans/

# Type checking
pyright titans/
```

## 📊 Benchmarks

Throughput, latency, and memory usage depend on hardware, JAX/XLA compilation settings, sequence length, and variant configuration. Measure performance on your target hardware using the built-in benchmark runner:

```bash
titans-benchmark
# or
python examples/benchmark.py
```

## 📚 Paper Implementation

This implementation closely follows the original paper:

- ✅ **Neural Long-term Memory**: Gradient descent with momentum and weight decay
- ✅ **Four Variants**: MAC, MAG, MAL, and LMM architectures
- ✅ **Test-time Learning**: Memory adaptation during inference
- ✅ **Scalability**: Handles 2M+ token sequences
- ✅ **Performance**: Competitive with Transformers while scaling better

### Key Differences from Paper

1. **Framework**: Uses Flax NNX instead of PyTorch for better JAX integration
2. **Optimizations**: Additional memory-efficient implementations
3. **Production Features**: Complete tooling for real-world deployment

## 🛡️ License

This project is licensed under the MIT License - see the [LICENSE](https://github.com/mahdi-shafiei/titans-flax/blob/main/LICENSE) file for details.

## 📜 Citation

If you use this implementation in your research, please cite both the original paper and this implementation:

```bibtex
@article{behrouz2025titans,
  title={Titans: Learning to Memorize at Test Time},
  author={Behrouz, Ali and Zhong, Peilin and Mirrokni, Vahab},
  journal={arXiv preprint arXiv:2501.00663},
  year={2025}
}

@software{titans_flax_implementation,
  title={Titans: Learning to Memorize at Test Time - Flax NNX Implementation},
  author={Mahdi Shafiei},
  year={2026},
  url={https://github.com/mahdi-shafiei/titans-flax}
}
```

## 🙏 Acknowledgments

- Original paper authors: Ali Behrouz, Peilin Zhong, and Vahab Mirrokni
- Google Research for the original Titans research
- JAX and Flax teams for the excellent framework
- Community contributors and testers

## 📞 Support

- 📖 **Documentation**: [titans-flax.readthedocs.io](https://titans-flax.readthedocs.io)
- 🐛 **Bug Reports**: [GitHub Issues](https://github.com/mahdi-shafiei/titans-flax/issues)
- 💬 **Discussions**: [GitHub Discussions](https://github.com/mahdi-shafiei/titans-flax/discussions)
- 📧 **Email**: mahdi@avitai.bio

---

⭐ **Star this repository if you find it useful!** ⭐
