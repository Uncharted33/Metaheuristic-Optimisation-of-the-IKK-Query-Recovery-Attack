# Metaheuristic Optimisation of the IKK Query-Recovery Attack

This repository contains the implementation used for a Master's thesis comparing **Simulated Annealing (SA)**, **Evolution Strategies (ES)**, and **Genetic Algorithms (GA)** for query recovery from co-occurrence leakage in searchable symmetric encryption.

## Framework Attribution

This project builds on the IKK query-recovery attack framework developed by Ruben Groot Roessink:

[Original IKK Query-Recovery Attack Repository](https://github.com/rubengrootroessink/IKK-query-recovery-attack)

The original framework provides the IKK implementation, data preprocessing, co-occurrence matrix generation, simulation architecture, and Simulated Annealing baseline. This repository extends it with ES and GA implementations, experiment analysis, and statistical comparison.

For details on the inherited data-processing pipeline and legacy simulations, see the upstream repository.

## Repository Map

| Marker | Status |
|--|---|
| 🟩 | New thesis component |
| 🟨 | Modified for this thesis |
| 🟦 | Inherited and actively used |
| 🔘 | Retained from the original framework; not part of the current thesis workflow |
| 📦 | Dataset or generated output |

```text
.
├── 🟨 main.py
├── 🟨 config.py
├── 🟩 analizer.py
├── 🟩 mann_whitney.py
├── 🔘 Apache_dataset_crawler.py
├── 🟦 requirements.txt
│
├── 📦 Datasets/
├── 📦 StemmedDatasets/
├── 📦 Results/
│
├── ikk/
│   ├── 🟦 ikk.py
│   ├── 🟨 optimizers.py              # SA baseline, ES, and GA
│   ├── 🟦 matrix_generation.py
│   ├── 🟦 dataset_extraction.py
│   ├── 🟦 word_extraction.py
│   ├── 🟦 distribution.py
│   ├── 🟦 similarity_calculation.py
│   ├── 🟨 params.py
│   ├── 🟦 read_write.py
│   ├── 🔘 send_mail.py
│   │
│   └── simulations/
│       ├── 🟦 abstracted_simulation.py
│       ├── 🔘 rq_1_coocsim.py
│       ├── 🔘 rq_2_paramsim.py
│       ├── 🔘 rq_3_deterministicikk.py
│       ├── 🟨 rq_4_multipleruns.py   # active thesis experiment
│       └── 🔘 rq_5_querydist.py
│
└── 🔘 test/
```

## Running Experiments

All experiments are launched through `main.py`.

```bash
python main.py --help
```

The default command runs the multiple-runs simulation with the Genetic Algorithm:

```bash
python main.py
```

The thesis experiments use simulation `M`, corresponding to `rq_4_multipleruns.py`.

```bash
python main.py -s M -o <sa|es|ga> -n <runs> [algorithm-specific arguments]
```

### Common Arguments

| Argument | Description | Default |
|---|---|---:|
| `-s`, `--simulation` | Simulation module; use `M` for the thesis workflow | `M` |
| `-o`, `--optimizer` | Optimiser: `sa`, `es`, `ga`, or `dummy` | `ga` |
| `-n`, `--num-runs` | Number of independent runs | `1` |
| `--test-run` | Reduced settings for testing | Disabled |

### Simulated Annealing

```bash
python main.py -s M -o sa -n 20 \
  --init-temperature 1.0 \
  --cooling-rate 0.999 \
  --reject-threshold 50000
```

### Evolution Strategy

```bash
python main.py -s M -o es -n 20 \
  --mu 10 --lam 100 --gens 7500 \
  --m-rate 0.2 --k 5
```

`--m-rate` specifies the probability of a swap mutation. Otherwise, the mutation replaces one assignment with an unused keyword. Use `--plus` to enable plus selection; without it, only offspring form the next generation.

### Genetic Algorithm

```bash
python main.py -s M -o ga -n 20 \
  --pop-size 100 --gens 7500 \
  --elite-size 0.2 --p-trunc 0.2 \
  --c-rate 0.4 --m-rate 0.2 \
  --c-type apx
```

| `--c-type` | Crossover operator |
|---|---|
| `oop` | One-point order crossover |
| `rop` | One-point partially mapped crossover |
| `otp` | Two-point order crossover |
| `msk` | Uniform mask crossover with repair |
| `apx` | Agreement-preserving crossover |

Arguments that do not apply to the selected optimiser are ignored. Omitted arguments use the defaults defined in `main.py`.

## Outputs

Experimental results are written under `Results/`.

- `analizer.py` processes and visualises results.
- `mann_whitney.py` performs non-parametric statistical comparisons between result distributions.

## License

This repository is a derivative work of the IKK Query-Recovery Attack framework by Ruben Groot Roessink.

The original framework is licensed under the **BSD 3-Clause License**. The original licence notice and full licence text are retained in [`LICENSE.MD`](LICENSE.MD). Thesis-specific modifications are also released under the BSD 3-Clause License.

## References

- M. S. Islam, M. Kuzu, and M. Kantarcioglu. *Access Pattern Disclosure on Searchable Encryption: Ramification, Attack and Mitigation*. NDSS, 2012.
- S. Luke. *Essentials of Metaheuristics*. 2nd ed., 2013.
- R. Groot Roessink. *IKK Query-Recovery Attack*.
