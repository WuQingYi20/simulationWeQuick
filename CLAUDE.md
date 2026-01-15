# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an agent-based model (ABM) simulation studying collective action dynamics through identity frame switching (I-frame vs We-frame). Built with Mesa 3.x framework, it implements a "Triple Barrier Model" based on Prospect Theory to simulate how psychological barriers affect cooperation in common-pool resource scenarios.

## Commands

```bash
# Activate virtual environment
.\venv\Scripts\activate   # Windows
source venv/bin/activate  # Unix

# Run full simulation (all figures + ablation study)
python simulation.py

# Run ablation study only (fig10-12 + CSV)
python simulation.py --ablation

# Skip ablation study (faster, fig1-9 only)
python simulation.py --no-ablation

# Install dependencies (Mesa, numpy, pandas, matplotlib, seaborn)
pip install mesa numpy pandas matplotlib seaborn
```

## Architecture

### Core Components (simulation.py)

**IdentityAgent (mesa.Agent)**: Agent with dual identity frames
- `frame`: Current identity ("I" = competitive, "We" = cooperative)
- `time_in_frame`: Duration in current identity (affects Barrier 3)
- Harvesting strategies:
  - I-frame: Nash equilibrium (`resource / (2 * N)`)
  - We-frame: Social optimum (`(r * resource) / N`)

**CollectiveActionModel (mesa.Model)**: Environment with logistic resource regrowth
- Resource regeneration: `r * R * (1 - R/K) - total_harvest`
- Uses Mesa 3.x patterns: `agents.shuffle_do("step")` instead of scheduler

### Triple Barrier Decision Logic

The `decide_switching()` method implements three psychological barriers:

1. **Barrier 1 (Activation Threshold)**: Utility differential must exceed `theta` before any switching probability
2. **Barrier 2 (Asymmetric Loss Aversion)**: We→I switching faces higher resistance (`lambda_We=1.4` vs `lambda_I=1.0`)
3. **Barrier 3 (Temporal Lock-in)**: Probability decays by `exp(-gamma * time_in_frame)`

### Key Parameters (PARAMS dict)

| Parameter | Default | Description |
|-----------|---------|-------------|
| theta | 0.5 | Activation threshold |
| lambda_We | 1.4 | We-frame loss aversion coefficient |
| gamma | 0.08 | Temporal decay rate |
| beta | 5.0 | Sigmoid sensitivity |
| r | 0.4 | Resource regeneration rate |

### Ablation Study (Section 5)

**Model Variants** (`ABLATION_VARIANTS` dict):
| Variant | θ | Asymmetry | Temporal |
|---------|---|-----------|----------|
| Baseline | 0.0 | none | none |
| M1 | 0.5 | none | none |
| M2 | 0.5 | symmetric | none |
| M3 | 0.5 | asymmetric | none |
| M4a | 0.5 | none | unbounded |
| M4b | 0.5 | none | bounded |
| Full | 0.5 | asymmetric | bounded |

**Temporal Modes**:
- `unbounded`: Original `exp(-γt)` decay
- `bounded`: New habit model `H(t) = H_max * (1 - exp(-k*t))`, `P_switch = P_base * (1 - H(t))`

**Asymmetry Modes**:
- `none`: No loss aversion (λ=1.0 both directions)
- `symmetric`: Same λ_We for both directions
- `asymmetric`: We→I faces higher barrier (λ_We > λ_I)

## Generated Outputs

Running `simulation.py` produces 12 PNG figures + 1 CSV:
- `fig1-3`: Theoretical visualizations of each barrier
- `fig4`: Baseline resource dynamics
- `fig5`: Sensitivity heatmap (theta × initial_we_ratio)
- `fig6`: Hysteresis loop (path dependency)
- `fig7`: Early intervention timing effects
- `fig8-9`: Lambda and gamma parameter sensitivity
- `fig10`: Ablation comparison bar charts (7 variants)
- `fig11`: Hysteresis comparison (M2 vs M3 vs Full)
- `fig12`: Intervention window comparison (M4a vs M4b vs Full)
- `ablation_results.csv`: Full metrics for all variants
