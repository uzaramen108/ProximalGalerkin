# ProximalGalerkin

[![Launch on Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/METHODS-Group/ProximalGalerkin/HEAD)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14918044.svg)](https://doi.org/10.5281/zenodo.14918044)

This repository contains implementations of the proximal Galerkin finite element method and other proximal numerical methods for variational problems with inequality constraints derived in

```bibtex
@misc{dokken2025latent,
      title={The latent variable proximal point algorithm for variational problems with constraints},
      author={Dokken, {J\o rgen} S. and Farrell, Patrick~E. and Keith, Brendan and Papadopoulos, Ioannis~P.A. and Surowiec, Thomas~M.},
      year={2025},
}
```

Please cite the aforementioned manuscript if using the code in this repository.

## Installation instructions

We provide a single docker container `ghcr.io/methods-group/proximalgalerkin` from [Proximal Galerkin Docker container registry](https://github.com/METHODS-Group/ProximalGalerkin/pkgs/container/proximalgalerkin) that provides an installation of all dependencies used in the examples of this paper.

One can start the image with

```bash
docker run -ti -v $(pwd):/root/shared --name=proximal-examples ghcr.io/methods-group/proximalgalerkin:v0.3.0
```

This shares the current directory with the docker container under the location `/root/shared`.
To restart this container at a later instance call

```bash
docker container start -i proximal-examples
```

Within this installation you find all examples under `/root/LVPP`.

### MFEM

When wanting to run [MFEM](https://mfem.org/)-examples, one has to navigate to
`/root/LVPP/mfem/examples` and call `make name_of_example` to compile the corresponding demo.

The MFEM scripts from this paper are already placed in this location in the container.

### FEniCS/Firedrake compatibility

FEniCS and Firedrake are installed in separate virtual environments within the container.
At launch, the user gets to use `FEniCS` by default.
To change to `Firedrake`, call

```bash
source firedrake-mode
```

To change back to `FEniCS` call

```bash
source dolfinx-mode
```

## Table of Examples and Figures

The following table associates each implementation to the examples and figures in the paper. Further information to run the codes is provided for each specific example can be found in the corresponding folder.

| Figure |                                 Folder                                 |              Backend              | Problem Type                 |
| :----: | :--------------------------------------------------------------------: | :-------------------------------: | ---------------------------- |
| Custom | [01_obstacle_problem](./examples/01_obstacle_problem/) | FEniCSx (DOLFINx) | Circular membrane obstacle problem with a grid-shaped pipe support |
|   4    |                [02_signorini](./examples/02_signorini)                 |              FEniCS               | Signorini                    |
|   5    |                 [03_fracture](./examples/03_fracture/)                 |         Firedrake/FEniCS          | Fracture                     |
|   6    |               [04_multiphase](./examples/04_multiphase)                |              FEniCS               | Cahn-Hilliard                |
|   7    |        [05_obstacle_type_qvi](./examples/05_obstacle_type_qvi/)        |         Gridap.jl/FEniCS          | Thermoforming QVI            |
|   8    |     [06_gradient_constraints](./examples/06_gradient_constraints)      |              FEniCS               | Gradient constraint          |
|   9    |   [07_eigenvalue_constraints](./examples/07_eigenvalue_constraints)    |         Firedrake/FEniCS          | Landau–de Gennes             |
|   10   | [08_intersecting_constraints](./examples/08_intersecting_constraints/) |         Firedrake/FEniCS          | Intersections of constraints |
|   11   |                  [09_eikonal](./examples/09_eikonal)                   |            MFEM/FEniCS            | Eikonal equation             |
|   12   |             [10_monge_ampere](./examples/10_monge_ampere)              |         Firedrake/FEniCS          | Monge-Ampere                 |

### Modified obstacle problem: steady-state analysis of a circular membrane

The original `01_obstacle_problem` example was adapted for the undergraduate thesis *Steady-State Analysis of the Obstacle Problem for a Circular Membrane Using the LVPP Method*. The modified implementation models the downward deformation of a circular membrane under a prescribed distributed load while preventing the membrane from penetrating a grid-shaped pipe support.

#### Model

- **Computational domain:** a unit-radius circular disk, with the membrane displacement fixed to zero along the outer boundary.
- **External load:** a uniform prescribed load, set to `f = -1.0` in the study. This is a simplified load representing the pressure effect on the membrane; it is not a pressure field obtained from a coupled CFD calculation.
- **Obstacle geometry:** two orthogonal arrays of cylindrical pipes, represented on the membrane plane by an obstacle function `φ(x, y)`.
- **Non-penetration constraint:** the membrane displacement `u` must satisfy `u ≥ φ`.

The pipe geometry is defined using the pipe radius `R_p = 0.02`, grid spacing `L = 0.2`, and pipe top elevation `Z_T = -0.02` (giving the pipe-axis elevation `Z_c = -0.04`). The obstacle function is constructed from the upper surfaces of the pipe cross-sections.

#### Numerical method

The modified implementation uses the LVPP-based Proximal Galerkin (PG) method with FEniCSx/DOLFINx. The inequality constraint is incorporated through the latent-variable transformation

\[
u = \phi + \exp(\psi),
\]

which enforces `u > φ` by construction. The membrane displacement and latent variable are approximated with continuous Lagrange finite elements of degree P1 or P2 on triangular meshes. Coarse, medium, and fine mesh resolutions are used.

At each LVPP step, the coupled saddle-point system for the displacement and latent variable is solved with Newton's method. The proximal parameter is updated using a double-exponential rule, with `C = 1.0`, `r = 1.5`, `q = 1.5`, `α_max = 100.0`, and initial value `α_0 = 1.0`. The outer iteration uses the displacement-change criterion `||u_(k+1) - u_k||_L2 < 10^-4`.

#### Solver comparison and reported findings

The PG results are compared under the same discretization conditions with IPOPT (with and without an analytical Hessian), GALAHAD, and PETSc SNES (`vinewtonssls`). The comparison considers convergence, obstacle feasibility, complementarity, primal increments, and the contact-pressure distribution.

The thesis reports the following findings:

- Mesh refinement produces a convergent membrane-displacement profile, supporting mesh independence for the modeled case.
- The LVPP iteration tracks feasibility, dual feasibility, complementarity, and primal increments as the solution approaches the constrained state.
- For P2 elements, the PG method preserves the obstacle bound and produces a continuous contact-pressure distribution along the contact region.
- The other tested solvers may converge in some settings, but the thesis reports that PG is the only tested method that structurally preserves the bound for higher-order elements in the examined comparisons.
- PG also has a computational-cost trade-off: its repeated proximal updates can make the calculation more expensive, and GALAHAD showed a lower feasibility measure in the reported comparison.

These findings apply to the simplified membrane-and-obstacle model studied in the thesis. Since the applied load is prescribed rather than obtained from a coupled fluid-flow simulation, the results should not be interpreted as a fully coupled fluid–structure interaction analysis.

For the full model assumptions, numerical settings, solver comparisons, and discussion of limitations, see the thesis *Steady-State Analysis of the Obstacle Problem for a Circular Membrane Using the LVPP Method*.

