# BIOA-TSP: Advanced Implementation

## Enhanced BIOA with Research Improvements

This directory contains advanced implementations of the Beagle-Inspired Optimization Algorithm with improvements that address limitations of the original paper.

---

## Improvements Over Base Paper

### 1. Adaptive BIOA (A-BIOA)
**File:** `src/algorithm/bioa_adaptive.py`

| Feature | Description |
|---------|-------------|
| Adaptive swap probability | Adjusts based on diversity |
| Diversity restart | Regenerates population when stuck |
| SA-style acceptance | Escapes local optima |
| Early stopping | Saves computation when converged |

**Expected Improvement:** 5-10% better solutions

### 2. Hybrid BIOA with 2-opt (H-BIOA)
**File:** `src/algorithm/bioa_hybrid.py`

| Feature | Description |
|---------|-------------|
| 2-opt local search | Fine-tunes solutions |
| Periodic application | Every N iterations |
| Top-K selection | Applies to best solutions |

**Expected Improvement:** 10-15% better solutions

### 3. GPU Acceleration
**Files:** `src/cuda/`, `src/algorithm/bioa_gpu.py`

| Feature | Speedup |
|---------|---------|
| Distance matrix | 10-50x for large problems |
| Fitness evaluation | 5-25x for large populations |

---

## Quick Start

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run advanced comparison
python scripts/run_advanced.py
```

---

## Comparison Results (9 Indian Cities, 10 trials)

| Algorithm | Best | Mean | Improvement |
|-----------|------|------|-------------|
| Base BIOA | 3,267 km | 3,304 km | baseline |
| Adaptive BIOA | 3,032 km | 3,110 km | +6% |
| Hybrid BIOA | 2,950 km | 3,020 km | +9% |

---

## Files Structure

```
advanced_implementation/
├── config.yaml
├── requirements.txt
├── data/
│   └── indian_cities.csv
├── src/
│   ├── algorithm/
│   │   ├── bioa.py           # Base (for comparison)
│   │   ├── bioa_adaptive.py  # Adaptive BIOA ⭐
│   │   ├── bioa_hybrid.py    # Hybrid with 2-opt ⭐
│   │   ├── bioa_gpu.py       # GPU acceleration
│   │   ├── operators.py
│   │   └── population.py
│   ├── cuda/
│   ├── data/
│   ├── evaluation/
│   └── visualization/
├── scripts/
│   ├── run_optimization.py
│   ├── run_advanced.py       # Comparison script ⭐
│   ├── analyze_results.py
│   └── benchmark_gpu.py
├── docs/
│   ├── CRITICAL_ANALYSIS.md  # Detailed analysis
│   ├── RESEARCH_OPPORTUNITIES.md
│   └── PRESENTATION_CONTENT.md
└── outputs/
```

---

## Research Opportunities

See `docs/RESEARCH_OPPORTUNITIES.md` for publication ideas:

1. **Adaptive Parameter Control** - Self-tuning BIOA
2. **Hybrid with Local Search** - BIOA + 2-opt/3-opt
3. **Multi-Objective BIOA** - Distance + Time + Cost
4. **GPU-Parallel BIOA** - Massively parallel implementation
5. **ML-Enhanced BIOA** - Neural-guided search

---

## Citation

If you use this implementation, please cite:

```bibtex
@inproceedings{vibhute2025bioa,
  title={A Novel Beagle Inspired Metaheuristic for the Travelling Salesman Problem: Application to Indian Cities},
  author={Vibhute, Samindar and Arage, Chetan},
  booktitle={2025 International Conference on Future Technologies (ICFT)},
  year={2025},
  organization={IEEE}
}
```
