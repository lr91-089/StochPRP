# Managing Uncertain Vehicle Availability in Production Routing: An Equivalent Deterministic Formulation

Code for the computational experiments on the stochastic multi-vehicle production routing problem (PRP) with uncertain vehicle availability.

## Contents

| File | Description |
|---|---|
| `benders.py` | Benders decomposition (branch-and-Benders-cut) |
| `extensive_form.py` | Extensive form of the stochastic model |
| `het_prp.py` | Heterogeneous-fleet PRP model |
| `construction_procedure.py` | Construction heuristic used as a MIP start |
| `construction_procedure_benders.py` | Construction heuristic used as a MIP start for the Benders approach |
| `tsp_heuristic_construction.py` | Route construction (Christofides, nearest neighbour) used by the construction heuristics |
| `cap_sep_mip.py` | Exact MIP separation of fractional capacity inequalities (see [Third-party code](#third-party-code)) |
| `fleet_distributions.py` | Probability distributions for the number of available vehicles |
| `Instances.7z` | Benchmark instances used in the experiments, I1 and I3 only (see [Instances](#instances)) |

## Requirements

- Python 3.10 or newer
- Gurobi with a full license. The size-limited license that comes with `pip install gurobipy` is too small even for the smallest instances. Free academic licenses are available at <https://www.gurobi.com/academia/>.

Install the Python packages with:

```bash
pip install -r requirements.txt
```

## Instances

The experiments use the MVPRP benchmark instances from Adulyasak et al. (2014), available at:

<https://github.com/y-adulyasak/PRP_IRP_instances/tree/main/MVPRP>

Only the I1 and I3 instances of each instance class were used in our experiments (84 instances in total). These are included in this repository as `Instances.7z`; the I2 and I4 instances are available from the link above. Extract the archive in the repository root (for example with [7-Zip](https://www.7-zip.org/)) to get `Instances/MVPRP_Dataset_Rev/*.dat`.

According to its author, the MVPRP dataset was created from the Archetti et al. (2011) dataset using the method described in Adulyasak et al. (2014).

- Adulyasak, Y., Cordeau, J.-F., & Jans, R. (2014). Formulations and branch-and-cut algorithms for multivehicle production and inventory routing problems. *INFORMS Journal on Computing*, 26(1), 103–120. <https://doi.org/10.1287/ijoc.2013.0550>
- Archetti, C., Bertazzi, L., Paletta, G., & Speranza, M. G. (2011). Analysis of the maximum level policy in a production-distribution system. *Computers & Operations Research*, 38(12), 1731–1746.

## Usage

Each solver script solves one instance with one named setting. Run `python <script>.py --help` to list the available settings and options. Results are written as CSV files to `results/`.

```bash
# Benders decomposition
python benders.py --instance Instances/MVPRP_Dataset_Rev/MVPRP_C10_P3_V2_I1.dat --setting base --recourse-gamma 3

# Extensive form
python extensive_form.py --instance Instances/MVPRP_Dataset_Rev/MVPRP_C10_P3_V2_I1.dat --setting base

# Extensive form, deterministic counterpart (fleet size from the instance, no recourse penalties)
python extensive_form.py --instance Instances/MVPRP_Dataset_Rev/MVPRP_C10_P3_V2_I1.dat --setting extensive_form_determ

# Heterogeneous-fleet PRP
python het_prp.py --instance Instances/MVPRP_Dataset_Rev/MVPRP_C10_P3_V2_I1.dat --setting base

```

Common options:

- `--calc-root`: solve the root node only
- `--no-mipstart`: disable the construction heuristic warm start
- `--suffix`: extra tag appended to output file names

## Third-party code

`cap_sep_mip.py` was adapted, for directed edges, from the exact rounded capacity inequality separation code at <https://bitbucket.org/jonx0878/rcc_separation/src/master/>, which is based on:

- Pavlikov, K., Petersen, N. C., & Sørensen, J. L. (2024). Exact separation of the rounded capacity inequalities for the capacitated vehicle routing problem. *Networks*, 83(1), 197–209.
