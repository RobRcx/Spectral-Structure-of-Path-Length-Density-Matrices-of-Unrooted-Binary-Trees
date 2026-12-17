# Spectral Structure of Path-Length Density Matrices of Unrooted Binary Trees

Companion code and data for the paper, authored by **Daniele Catanzaro, Raffaele Pesenti, and Roberto Ronco**.

## Semidefinite relaxation

[`semidefinite/`](semidefinite/) compares [Skums’ relaxation](https://doi.org/10.1093/bioinformatics/btag591) of the Balanced Minimum Evolution Problem with and without a new spectral constrain derived from the minimum eigenvalue −1/4 of every path-length density matrix (PLDM) of an unrooted binary tree shown in our article.

Table 1 uses biological and synthetic [instances](semidefinite/instances/), with the following [solutions](semidefinite/solutions/). The paper used CVXPY 1.7.5 and MOSEK 11.2.5.

## Rational eigenvalues

[`rational/`](rational/) samples distinct tree shapes and searches their PLDM spectra for rational eigenvalues. The [summary](rational/conj1_summary_rational.txt) covers 3 to 500 leaves. The script counts every candidate as a match by construction.

## Examples

Run from the repository root with Python 3.12. The first example uses Clarabel.

```bash
python -m pip install numpy cvxpy==1.7.5 clarabel

python semidefinite/bmep_sdp.py --formulation skums \
  --synthetic uniform --n-values 6 --synthetic-count 1 --seed 1 \
  --compare-minus-quarter --solver CLARABEL \
  --out out/demo.xlsx --solutions-folder out/demo

python rational/rational_eigenvalues_random_checker.py --n-max 20 --distinct-shapes 500
```
