# seqgate

**Golden Gate assembly overhang selection and empirical ligation fidelity optimization.**

Part of the Bramante `seq` suite — built by [Bramante Biologics](https://bramantebio.com). Try the interactive web tool at [bramantebio.com/tools/golden-gate](https://bramantebio.com/tools/golden-gate).

## Why `seqgate`

- **All 9 empirical NEB ligation datasets bundled:** Ships both 4-bp overhang matrices (`BsaI-HFv2`, `BsmBI-v2`, `BbsI-HF`, `Esp3I`, `T4` at 25 °C / 37 °C, 1h / 18h) and the 3-bp `SapI` matrix inside a single compact wheel—no external downloads or web logins required.
- **Exact, orientation-invariant fidelity math:** Stoichiometric ligation scoring that is invariant to strand orientation and explicitly penalizes palindromic self-ligation (`AATT`, `GATC`, `GCGC`, ...) and reverse-complement junction collisions (`AATG` + `CATT`).
- **Fast deterministic optimization out of the box:** Seeded simulated annealing (`optimize_overhang_set`) designs high-fidelity multi-part sets with locked/mandatory overhangs (such as MoClo promoter/terminator scars) and forbidden-overhang exclusions without requiring external solver dependencies—optional OR-Tools CP-SAT (`seqgate[cpsat]`) and Matplotlib heatmaps (`seqgate[plot]`) stay strictly opt-in.
- **Sequence-to-overhang design:** `OverhangsSelector` and `SimulatedAnnealingOptimizer` select optimal cut coordinates directly inside target sequence intervals for scarless assemblies.

## Installation

```bash
pip install seqgate
```

Optional extras:

```bash
# Exact CP-SAT constraint solver via OR-Tools
pip install "seqgate[cpsat]"

# Ligation heatmap plotting via Matplotlib
pip install "seqgate[plot]"

# Everything
pip install "seqgate[all]"
```

## Quickstart

### Score an overhang set

```python
from seqgate import calculate_set_fidelity, get_annealing_matrix

matrix = get_annealing_matrix(enzyme="BsaI", temperature="37C")
fidelity, per_junction = calculate_set_fidelity(matrix, ["AGGA", "GTGG", "CAGG", "ATCC"])
print(f"Estimated assembly fidelity: {fidelity:.2%}")
```

### Optimize a high-fidelity overhang set (including fixed junctions)

```python
from seqgate import optimize_overhang_set

# 12-junction BsaI assembly preserving MoClo promoter/terminator scars
overhangs, fidelity = optimize_overhang_set(
    n_overhangs=12,
    enzyme="BsaI",
    fixed_overhangs=["GGAG", "CGCT"],
    random_seed=42,
)
print(overhangs, f"{fidelity:.2%}")

# 8-junction 3-bp SapI assembly
sapi_overhangs, sapi_fidelity = optimize_overhang_set(
    n_overhangs=8,
    enzyme="SapI",
    random_seed=42,
)
print(sapi_overhangs, f"{sapi_fidelity:.2%}")
```

### Select cut sites within sequence intervals and refine with simulated annealing

```python
from seqgate import OverhangsSelector, SimulatedAnnealingOptimizer

selector = OverhangsSelector(gc_min=0.25, gc_max=0.75, differences=1)
selector.initialize(temperature="37C", enzyme="BsaI")

sequence = "ATGCTAGCTAGCGATCGATCGTAGCTAGCTAGCATGCATCGATCG"
solution, initial_fidelity = selector.cut_sequence(
    sequence=sequence,
    intervals=[(6, 20), (24, 38)],
    include_extremities=False,
)

optimizer = SimulatedAnnealingOptimizer(selector, iterations=2000, random_seed=42)
best_solution, best_fidelity = optimizer.optimize()
```

## Supported Enzymes & Conditions

All 9 empirical ligation count matrices are bundled directly inside `seqgate`:

| Temperature | Key | Matrix File | Overhang Size | Source |
|---|---|---|---|---|
| `37C` | `BsaI` | `BsaI-HFv2.csv` | 4 bp (256 × 256) | Pryor et al. (2020) |
| `37C` | `BsmBI` | `BsmBI-v2.csv` | 4 bp (256 × 256) | Pryor et al. (2020) |
| `37C` | `BbsI` | `BbsI-HF.csv` | 4 bp (256 × 256) | Pryor et al. (2020) |
| `37C` | `Esp3I` | `Esp3I.csv` | 4 bp (256 × 256) | Pryor et al. (2020) |
| `37C` | `SapI` | `SapI.csv` | 3 bp (64 × 64) | Pryor et al. (2020) |
| `37C` | `01h` | `T4_01h_37C.csv` | 4 bp (256 × 256) | Potapov et al. (2018) |
| `37C` | `18h` | `T4_18h_37C.csv` | 4 bp (256 × 256) | Potapov et al. (2018) |
| `25C` | `01h` | `T4_01h_25C.csv` | 4 bp (256 × 256) | Potapov et al. (2018) |
| `25C` | `18h` | `T4_18h_25C.csv` | 4 bp (256 × 256) | Potapov et al. (2018) |

## Citations

If you use `seqgate` in published work, please cite the underlying empirical NEB ligation fidelity datasets:

- Potapov, V., Ong, J. L., Kucera, R. B., Langhorst, B. W., Bilotti, K., Pryor, J. M., Cantor, E. J., Canton, B., Knight, T. F., Evans, T. C., Jr., & Lohman, G. J. S. (2018). *Comprehensive Profiling of Four Base Overhang Ligation Fidelity by T4 DNA Ligase and Application to DNA Assembly*. **ACS Synthetic Biology**, 7(11), 2665–2674. https://doi.org/10.1021/acssynbio.8b00333
- Pryor, J. M., Potapov, V., Kucera, R. B., Bilotti, K., Cantor, E. J., & Lohman, G. J. S. (2020). *Enabling one-pot Golden Gate assemblies of unprecedented complexity using data-optimized assembly design*. **PLOS ONE**, 15(9), e0238592. https://doi.org/10.1371/journal.pone.0238592

## License & Attribution

MIT License — Copyright (c) 2026 Bramante Biologics Corporation. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full third-party attribution to the Edinburgh Genome Foundry (`tatapov` / `goldenhinges`, MIT).
