# BIOA-TSP: Paper Implementation

## Faithful Implementation of the Original Research Paper

This directory contains a faithful implementation of the Beagle-Inspired Optimization Algorithm (BIOA) as described in the original paper, with added CUDA acceleration for scalability.

### Reference Paper
> **"A Novel Beagle Inspired Metaheuristic for the Travelling Salesman Problem: Application to Indian Cities"**
> - Authors: Samindar Vibhute, Chetan Arage
> - Conference: 2025 International Conference on Future Technologies (ICFT)

---

## What's Included

### Core Algorithm (As Per Paper)
- `src/algorithm/bioa.py` - Base BIOA implementation
- `src/algorithm/operators.py` - Hunt update mechanism
- `src/algorithm/population.py` - Population initialization

### CUDA Acceleration (Extension)
- `src/cuda/` - GPU-accelerated distance matrix and fitness evaluation
- `src/algorithm/bioa_gpu.py` - GPU-enabled BIOA class

### Parameters (Paper Defaults)
| Parameter | Value |
|-----------|-------|
| Population Size | 20 |
| Max Iterations | 200 |
| Swap Probability | 0.2 |
| Distance Metric | Geodesic |

---

## Quick Start

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run optimization
python scripts/run_optimization.py
```

---

## Expected Results (9 Indian Cities)

| Metric | Value |
|--------|-------|
| Best Distance | ~3,200-3,300 km |
| Execution Time | ~0.02 seconds |
| Improvement | ~10-15% from random |

---

## Files Structure

```
paper_implementation/
├── config.yaml              # Paper parameters
├── requirements.txt         # Dependencies
├── data/
│   └── indian_cities.csv    # 162 cities dataset
├── src/
│   ├── algorithm/
│   │   ├── bioa.py          # Core BIOA (paper)
│   │   ├── bioa_gpu.py      # GPU extension
│   │   ├── operators.py     # Hunt update
│   │   └── population.py    # Initialization
│   ├── cuda/                # GPU acceleration
│   ├── data/                # Data loading
│   ├── evaluation/          # Fitness functions
│   └── visualization/       # Plots and maps
├── scripts/
│   ├── run_optimization.py  # Main entry point
│   └── benchmark_gpu.py     # GPU benchmark
└── outputs/                 # Results
```

---

## Notes

- This implementation follows the paper exactly
- CUDA acceleration is optional (auto-detects GPU)
- For improvements, see `../advanced_implementation/`
