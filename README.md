# Periodic homogenization of heat conduction in perforated plates

Built on [FEniCSx](https://fenicsproject.org) and gmsh, this code applies first-order two-scale homogenization to steady heat conduction in a plate whose insulating holes repeat with period $\varepsilon$, and validates it against a direct numerical simulation (DNS) that resolves every hole. The macroscopic temperature $T$ is accurate to $O(\varepsilon^{0.97})$, and adding the corrector $\varepsilon\chi\cdot\nabla T$ improves this to $O(\varepsilon^{2.02})$, as the asymptotic expansion predicts.

<p align="center">
  <img src="figures/homogenization_error.png" width="62%" alt="Error of the macroscopic field and of the two-scale reconstruction against the DNS, versus cell size">
</p>

The work was carried out from June to July 2026, and the report, last revised in November 2026, is in [`report/homogenization_report.pdf`](report/homogenization_report.pdf).

## Method

The fine-scale temperature is approximated by

$$
u^\varepsilon(x) \approx T(x) + \varepsilon \sum_{j=1}^{2} \chi_j\left(\frac{x}{\varepsilon}\right)\frac{\partial T}{\partial x_j}(x),
$$

where the correctors $\chi_j$ live on the unit cell $Y=[0,1]^2$, so the homogenized model only ever meshes a single hole. The four steps are implemented in `src/homogenization/solver.py`.

1. `solve_corrector` computes $\chi_j$ from

   ```math
   \nabla\cdot\big(\kappa(e_j+\nabla\chi_j)\big)=0
   ```

   in the solid part of $Y$, with zero flux through the hole and periodicity imposed by `dolfinx_mpc`.
2. `compute_effective_tensor` returns

   ```math
   \kappa^\star_{ij}=\frac{1}{|Y|}\int_{Y_{\text{solid}}}\kappa(e_j+\nabla\chi_j)\cdot e_i\ dx
   ```

3. `solve_macro` solves $\nabla\cdot(\kappa^\star\nabla T)=0$ on a mesh without holes.
4. `reconstruct_fine_scale` forms $T+\varepsilon\chi\cdot\nabla T$.

The DNS benchmark relies on `solve_heat` and `apparent_tensor`, and all computations run on curved meshes with P2 elements.

## Results

### Field error

The DNS runs on an exact $n\times n$ tiling of the cell, with $\varepsilon=0.8/n$ for $n=2,\dots,12$, $u=0$ and $u=1$ on the left and right edges, and insulation elsewhere. The hole is an ellipse with semi-axes $0.3$ and $0.12$ rotated by $40^\circ$, and errors are sampled on a $40\times40$ grid of interior points.

| | Rate for $n\ge4$ | Value at $n=12$ |
|---|---|---|
| $\text{RMS}(u_{\text{DNS}}-T)$ | $\varepsilon^{0.97}$ | $4.2\times10^{-3}$ |
| $\text{RMS}\big(u_{\text{DNS}}-(T+\varepsilon\chi\cdot\nabla T)\big)$ | $\varepsilon^{2.02}$ | $2.0\times10^{-5}$ |

The fit leaves out $n=2,3$, whose sampling region reaches the boundary layers at the Dirichlet edges. A third level of mesh refinement changes the two-scale error by only 0.05–1% at every $\varepsilon$, so discretization does not affect these curves.

### Conductivity of finite samples

Imposing $u=x_j$ all around an $n\times n$ sample and averaging the flux gives an apparent tensor that bounds $\kappa^\star$ from above and differs from it through a boundary layer of width $\sim\varepsilon$. It converges as $\varepsilon^{1.00}$ for both a circle of radius $0.3$ and the tilted ellipse.

<p align="center">
  <img src="figures/tensor_convergence.png" width="95%" alt="Relative difference between the sample tensor and the effective tensor, versus cell size">
</p>

### Hole shape

At fixed area, stretching the ellipse along $x$ raises $\kappa^\star_{11}$ and lowers $\kappa^\star_{22}$, while rotating it creates an off-diagonal $\kappa^\star_{12}$ that vanishes at $0^\circ$ and $90^\circ$ and peaks at $45^\circ$.

<p align="center">
  <img src="figures/ellipse_aspect_sweep.png" width="42%" alt="Effective conductivity versus aspect ratio of the ellipse at constant area">
  <img src="figures/ellipse_rotation_sweep.png" width="42%" alt="Effective conductivity versus rotation angle of the ellipse">
</p>

<p align="center">
  <img src="figures/cell_fields.png" width="80%" alt="Unit-cell temperature and heat flux for a circular and an elliptical hole">
</p>

*Cell temperature $t_x=x+\chi_x$ and heat flux under a unit gradient along $x$. The tilted ellipse deflects the flow sideways, which is what $\kappa^\star_{12}$ measures.*

### Why P2 on curved meshes

The DNS mesh must resolve every hole, so its relative error does not shrink with $\varepsilon$, and with P1 elements it masked the effect being measured. For a circle, where symmetry makes the expansion exact under the field-error boundary conditions, the conductivity measured from the DNS missed $\kappa^\star_{11}$ by 0.6% at every $\varepsilon$ with P1 and by 0.005% with P2. Straight edges make holes into polygons, and would add an $O(h^2)$ geometric error whatever the polynomial degree. This is why curved meshes are used.

## Installation

FEniCSx, `dolfinx_mpc` and gmsh come from conda-forge, and the environment file also installs this package in editable mode.

```bash
conda env create -f environment.yml
conda activate homogenization
```

Results were produced with Python 3.12, `dolfinx` 0.11, `dolfinx_mpc` 0.11 and gmsh 4.15. Older `dolfinx` versions will likely fail, since the code relies on recent features such as `petsc_options_prefix` and `dolfinx.io.gmsh`.

## Usage

Scripts run as `python scripts/<name>`, with times measured on two laptop cores.

| Script | Purpose | Time |
|---|---|---|
| `01_effective_tensor.py [--dns]` | full pipeline for one hole shape, saved to `output/` for ParaView | seconds |
| `02_ellipse_sweeps.py` | $\kappa^\star$ against aspect ratio and rotation | ~10 s |
| `03_cell_fields.py` | temperature and flux in the unit cell | seconds |
| `04_homogenization_error.py [--quick]` | field error of $T$ and of $T+\varepsilon\chi\cdot\nabla T$ | ~10 min |
| `05_tensor_convergence.py [--quick]` | apparent tensor of finite samples against $\kappa^\star$ | ~25 min |
| `06_mesh_figure.py` | rendering of the curved DNS mesh, needing only gmsh | seconds |
| `07_boundary_layer.py` | $O(\varepsilon)$ boundary layer under affine boundary conditions | ~5 min |

Scripts 04, 05 and 07 save their data to `results/` and redraw from it with `--plot-only`. `make figures` runs everything, and `pytest` checks the cell problem and $\kappa^\star$ in about five seconds.

Each script sets the hole through constants at its top, matching the arguments of `make_unit_cell` below.

```python
from homogenization.geometry import make_unit_cell
from homogenization.solver import solve_corrector, compute_effective_tensor

# Semi-axes along x and y before rotation, in unit-cell units. The rotation is
# counter-clockwise, and hole_radius_b=None gives a circle.
mesh, _, facets = make_unit_cell(hole_radius=0.4, hole_radius_b=0.15,
                                 hole_rotation_deg=55.0, mesh_ratio=150)
tx = solve_corrector(mesh, facets, "x")
ty = solve_corrector(mesh, facets, "y")
print(compute_effective_tensor(mesh, tx, ty))
# [[0.58518 0.12053]
#  [0.12053 0.68634]]
```

The report builds with `cd report && latexmk -pdf homogenization_report.tex`. Four of its figures are gmsh and ParaView renderings made outside the scripts, as [`figures/README.md`](figures/README.md) explains.

## Limitations

- Boundary tagging in `geometry._tag_boundaries_2d` compares coordinates with $0.5$, so it assumes a domain $[0,L]^2$ where $L>0.5$ and smooth holes whose semi-axes stay below $0.5$, and cannot yet handle polygonal ones.
- The largest DNS, at $n=12$, has about $10^6$ curved P2 triangles.
- The second-order rate was checked for one elliptical hole only, with constant boundary data and no source term.
- Run times of DNS and homogenization are not compared.
- `geometry.make_perforated_cube` builds 3D meshes, but the solvers are 2D only.

## License

MIT, see [`LICENSE`](LICENSE).
