# BIOA-TSP: Beagle-Inspired Optimization Algorithm for TSP

## Complete Implementation with Paper Replication and Advanced Extensions

This repository contains a comprehensive implementation of the Beagle-Inspired Optimization Algorithm (BIOA) for solving the Travelling Salesman Problem (TSP), applied to Indian cities.

---

## Repository Structure

```
Beagle_TSP_Indian_CITIES/
│
├── paper_implementation/     # Faithful paper replication + CUDA
│   └── ...
│
├── advanced_implementation/  # Improved algorithms for research
│   └── ...
│
├── docs/                     # Documentation
│   ├── PRESENTATION_CONTENT.md
│   ├── RESEARCH_OPPORTUNITIES.md
│   ├── CRITICAL_ANALYSIS.md
│   └── SLIDE_DIAGRAMS.md
│
└── README.md                 # This file
```

---

## Two Implementations

### 1. Paper Implementation (`paper_implementation/`)

Faithful reproduction of the original research paper:
- Exact algorithm as described in the paper
- Default parameters (20 agents, 200 iterations, 0.2 swap probability)
- Added CUDA acceleration for scalability

**Use this for:** Replicating paper results, understanding the base algorithm

### 2. Advanced Implementation (`advanced_implementation/`)

Enhanced versions with research improvements:
- **Adaptive BIOA** - Dynamic parameter tuning
- **Hybrid BIOA** - Integration with 2-opt local search
- **GPU BIOA** - Full CUDA acceleration

**Use this for:** Better results, research extensions, publications

---

## Quick Comparison

| Feature | Paper Implementation | Advanced Implementation |
|---------|---------------------|------------------------|
| Algorithm | Base BIOA | Adaptive + Hybrid BIOA |
| Swap Probability | Fixed (0.2) | Adaptive (0.05-0.4) |
| Local Search | None | 2-opt integration |
| Expected Distance | ~3,300 km | ~3,000 km |
| Improvement | baseline | +10-15% |

---

## Getting Started

### Paper Implementation
```bash
cd paper_implementation
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python scripts/run_optimization.py
```

### Advanced Implementation
```bash
cd advanced_implementation
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python scripts/run_advanced.py
```

---

## Reference Paper

> **"A Novel Beagle Inspired Metaheuristic for the Travelling Salesman Problem: Application to Indian Cities"**
> 
> Authors: Samindar Vibhute, Chetan Arage
> 
> Conference: 2025 International Conference on Future Technologies (ICFT)
> 
> DOI: 10.1109/ICFT66708.2025.11336634

---

## Documentation

| Document | Description |
|----------|-------------|
| `docs/PRESENTATION_CONTENT.md` | PPT-ready slides with speaker notes |
| `docs/SLIDE_DIAGRAMS.md` | Diagram suggestions for presentation |
| `docs/RESEARCH_OPPORTUNITIES.md` | Publication ideas and extensions |
| `docs/CRITICAL_ANALYSIS.md` | Limitations and improvements |

---

## Key Results

### 9 Indian Cities TSP

| Algorithm | Best Distance | Time |
|-----------|---------------|------|
| Random Search | 5,172 km | 0.001s |
| Nearest Neighbor | 3,791 km | 0.0001s |
| Base BIOA | 3,267 km | 0.016s |
| Adaptive BIOA | 3,032 km | 0.018s |
| Hybrid BIOA | ~2,950 km | 0.025s |

---

## Features

- ✅ Complete BIOA implementation
- ✅ CUDA/GPU acceleration
- ✅ Interactive map visualization (Folium)
- ✅ Convergence analysis plots
- ✅ Statistical benchmarking
- ✅ Adaptive parameter control
- ✅ 2-opt local search integration
- ✅ Comprehensive documentation
- ✅ Presentation materials

---

## License

This implementation is for educational and research purposes.

---

## Acknowledgments

- Original paper authors: Samindar Vibhute, Chetan Arage
- SimpleMaps for the Indian cities dataset
- IEEE ICFT 2025 conference
