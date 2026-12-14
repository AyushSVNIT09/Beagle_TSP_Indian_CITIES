# Diagram Suggestions for BIOA-TSP Presentation

## Slide-by-Slide Diagram Guide

---

## Slide 2: Problem Statement

### Diagram 1: TSP Visual Example
```
    A ●─────────────● B
      │╲           ╱│
      │  ╲       ╱  │
      │    ╲   ╱    │
      │      ╳      │
      │    ╱   ╲    │
      │  ╱       ╲  │
      │╱           ╲│
    D ●─────────────● C

    Suboptimal (crossing)    vs    Optimal (no crossing)
         A→B→D→C→A                    A→B→C→D→A
```

### Diagram 2: Factorial Growth
```
Cities (n) │ Possible Routes
───────────┼─────────────────
    5      │ 12
    10     │ 181,440
    15     │ 43 billion
    20     │ 60+ quadrillion
    
    [Exponential curve graph]
```

---

## Slide 3: Motivation

### Diagram: Beagle Pack Hunting
```
                    🎯 Prey (Optimal Solution)
                         │
                         │
    🐕 Leader ───────────┼──────────→
         ╱               │
        ╱                │
    🐕 Follower 1 ───────┼─────→
         ╲               │
          ╲              │
    🐕 Follower 2 ───────┼───→
                         │
    
    Followers adjust paths based on leader's direction
    but maintain some independence (exploration)
```

---

## Slide 4: Algorithm Overview

### Diagram: BIOA Flowchart
```
┌─────────────────────────────────────┐
│           START                     │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Initialize Random Population       │
│  (20 random tours)                  │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Evaluate Fitness                   │
│  (Calculate tour distances)         │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Identify Leader                    │
│  (Best tour = shortest distance)    │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Hunt Update                        │◄────┐
│  (Followers learn from leader)      │     │
└──────────────┬──────────────────────┘     │
               │                            │
               ▼                            │
┌─────────────────────────────────────┐     │
│  Greedy Selection                   │     │
│  (Keep better solutions)            │     │
└──────────────┬──────────────────────┘     │
               │                            │
               ▼                            │
        ┌──────────────┐                    │
        │ Max Iter?    │───── No ──────────┘
        └──────┬───────┘
               │ Yes
               ▼
┌─────────────────────────────────────┐
│           END                       │
│  Return best tour                   │
└─────────────────────────────────────┘
```

---

## Slide 5: Hunt Update Mechanism

### Diagram: Step-by-Step Swap
```
Position:    0   1   2   3   4   5   6   7
            ─────────────────────────────────
Leader:    │ 0 │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │
            ─────────────────────────────────
            
Follower:  │ 3 │ 7 │ 1 │ 5 │ 0 │ 2 │ 6 │ 4 │
            ─────────────────────────────────
                  ↑       
                  │ Position 1: Leader has '1'
                  │ Follower has '7', '1' is at position 2
                  │ SWAP positions 1 and 2
                  ▼
After:     │ 3 │ 1 │ 7 │ 5 │ 0 │ 2 │ 6 │ 4 │
            ─────────────────────────────────
                  ✓ Now matches leader at position 1
```

### Diagram: Exploration vs Exploitation Balance
```
    Swap Probability
    Low (0.1)                    High (0.5)
    ◄────────────────────────────────────────►
    
    More Exploration            More Exploitation
    (Maintain diversity)        (Follow leader closely)
    
    Risk: Slow convergence      Risk: Premature convergence
    
                    ↓
              Optimal: 0.1-0.2
              (Balance both)
```

---

## Slide 6: Mathematical Formulation

### Diagram: Geodesic Distance
```
                    ╭─────────────────╮
                   ╱                   ╲
                  ╱     Geodesic        ╲
                 ╱      Distance         ╲
                ╱       (curved)          ╲
    Mumbai ●───╱─────────────────────────╲───● Delhi
               ╲                         ╱
                ╲    Euclidean          ╱
                 ╲   (straight)        ╱
                  ╲                   ╱
                   ╲                 ╱
                    ╰───────────────╯
                    
    Geodesic: 1,148 km (actual travel distance)
    Euclidean: ~1,000 km (underestimates)
```

---

## Slide 8: Results

### Diagram: Optimized Route Map
```
                        ● Agra
                       ╱
                      ╱
            Jaipur ●─╱
                    │
                    │
            Indore ●
                    │
                    ╲
                     ╲
    Aurangabad ●──────● Nagpur
         │                │
         │                │
    Nashik ●              │
         │                │
         │                │
    Mumbai ●              ● Hyderabad
         │               ╱
         │              ╱
    Pune ●─────────────╯
    
    Total: 3,031.85 km
```

---

## Slide 9: Convergence

### Diagram: Convergence Plot
```
Distance (km)
    │
4500│ ●
    │  ╲
4000│   ╲
    │    ╲
3500│     ╲____
    │          ╲___
3000│              ╲_________●
    │
    └────────────────────────────
    0    50   100   150   200
              Iteration
              
    Rapid improvement → Gradual refinement → Stable
```

### Diagram: Diversity Over Time
```
Diversity
    │
1.0 │●
    │ ╲
0.8 │  ╲
    │   ╲
0.6 │    ╲
    │     ╲
0.4 │      ╲
    │       ╲___
0.2 │           ╲___
    │               ╲____●
0.0 │
    └────────────────────────────
    0    50   100   150   200
              Iteration
              
    High diversity → Convergence → Low diversity
    (Exploration)                  (Exploitation)
```

---

## Slide 10: Comparison

### Diagram: Algorithm Comparison Bar Chart
```
Distance (km)
    │
5500│                        ████
    │                        ████ Random (mean)
5000│                        ████
    │
4500│
    │
4000│           ████  ████
    │           ████  ████
3500│           ████  ████
    │  ████     ████  ████
3000│  ████     ████  ████
    │  ████     ████  ████
    └──────────────────────────
       BIOA     NN    Random
                      (best)
```

---

## Slide 12: GPU Acceleration

### Diagram: CPU vs GPU Parallelization
```
CPU (Sequential):
┌─────┐
│ d00 │→│ d01 │→│ d02 │→ ... →│ dnn │
└─────┘
Time: n² steps

GPU (Parallel):
┌─────┬─────┬─────┬─────┬─────┐
│ d00 │ d01 │ d02 │ ... │ d0n │  ← Thread block 1
├─────┼─────┼─────┼─────┼─────┤
│ d10 │ d11 │ d12 │ ... │ d1n │  ← Thread block 2
├─────┼─────┼─────┼─────┼─────┤
│ ... │ ... │ ... │ ... │ ... │
├─────┼─────┼─────┼─────┼─────┤
│ dn0 │ dn1 │ dn2 │ ... │ dnn │  ← Thread block n
└─────┴─────┴─────┴─────┴─────┘
Time: 1 step (all computed simultaneously)
```

---

## Slide 13: Applications

### Diagram: Application Icons
```
┌─────────────────────────────────────────────────────┐
│                                                     │
│   🚚 Logistics      🚗 Transport     🏭 Manufacturing│
│   ───────────      ───────────     ───────────────  │
│   Delivery         Ride-sharing    Tool paths       │
│   routing          optimization    optimization     │
│                                                     │
│   🏥 Healthcare    🏙️ Smart City   📦 Warehouse     │
│   ───────────      ───────────     ───────────────  │
│   Ambulance        Waste           Order            │
│   routing          collection      picking          │
│                                                     │
└─────────────────────────────────────────────────────┘
```

---

## Slide 14: Future Work

### Diagram: Research Roadmap
```
                    Current BIOA
                         │
         ┌───────────────┼───────────────┐
         │               │               │
         ▼               ▼               ▼
    ┌─────────┐    ┌─────────┐    ┌─────────┐
    │ Hybrid  │    │ Multi-  │    │ Dynamic │
    │ + 2-opt │    │Objective│    │   TSP   │
    └────┬────┘    └────┬────┘    └────┬────┘
         │               │               │
         └───────────────┼───────────────┘
                         │
                         ▼
                ┌─────────────────┐
                │  ML-Enhanced    │
                │     BIOA        │
                └─────────────────┘
```

---

## Color Scheme Suggestions

### Professional Academic Palette:
- **Primary:** Deep Blue (#1E3A5F)
- **Secondary:** Teal (#2E8B8B)
- **Accent:** Orange (#E67E22)
- **Background:** Light Gray (#F5F5F5)
- **Text:** Dark Gray (#333333)

### For Graphs:
- **BIOA:** Green (#27AE60)
- **Baseline:** Blue (#3498DB)
- **Comparison:** Orange (#E67E22)
- **Worst:** Red (#E74C3C)

---

## Image Assets to Include

1. **From Project Outputs:**
   - `outputs/plots/convergence.png`
   - `outputs/plots/convergence_with_diversity.png`
   - `outputs/plots/statistical_analysis.png`
   - `outputs/plots/parameter_sensitivity.png`
   - `outputs/plots/algorithm_flowchart.png`
   - `outputs/maps/optimized_route.html` (screenshot)

2. **External Images (with attribution):**
   - Beagle dog pack hunting (stock photo)
   - Map of India
   - GPU architecture diagram

3. **Create Custom:**
   - TSP example diagram
   - Hunt update animation
   - Application icons

---

## Animation Suggestions (for PowerPoint)

1. **Slide 4 (Algorithm Flow):**
   - Appear one box at a time
   - Arrows animate in sequence

2. **Slide 5 (Hunt Update):**
   - Show swap step by step
   - Highlight changed positions

3. **Slide 9 (Convergence):**
   - Line draws progressively
   - Annotations appear at key points

4. **Slide 10 (Comparison):**
   - Bars grow from bottom
   - BIOA bar highlighted last
