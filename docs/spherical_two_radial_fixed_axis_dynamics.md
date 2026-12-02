# Fixed-axis two-radial dynamics of H2+, HD+, and D2+

The serial [fixed-axis example](../examples/spherical/two_radial/non_bo_diatomic_fixed_axis_dynamics.py)
starts from a Davidson ground state with quantum motion in the
internuclear distance $R$. The molecular axis and pulse polarization
are along laboratory $z$, and the electronic projection is $m=0$.

Run from the repository root with the runtime dependencies active.

```bash
PYTHONPATH=. python examples/spherical/two_radial/non_bo_diatomic_fixed_axis_dynamics.py \
    --system 'H2+' --gauge length
```

The default FEM-DVR grids use five points per element, with boundaries
$r=[0,1,2,4,8,12]\,a_0$ and $R=[0,1,2,4,8]\,a_0$. The default angular
cutoff is $\ell_{\max}=4$, with Coulomb multipoles through
$\lambda_{\max}=2\ell_{\max}$. The example uses CODATA 2022 masses
and the Poisson Coulomb kernel. The grid is intended for a short
workflow check.

For $0<t<T$, the example uses

```math
A_z(t)=A_0\sin^2(\pi t/T),\qquad
E_z(t)=-\frac{\pi A_0}{T}\sin(2\pi t/T).
```

Both profiles vanish outside the pulse. The defaults are $T=8$ a.u. and
$A_0=0.05$ a.u., corresponding to a peak electric field of about
$0.0196$ a.u. Propagation ends at $T$ with a requested timestep of
$0.125$ a.u. The solver uses the electric field in length gauge and the
vector potential in velocity gauge. [Gauge and phase conventions](two_radial_dipole_interaction.md#fixed-molecular-axis)

## Absorbers and output

Set `--r-absorber` and `--R-absorber` independently to `cosine` or
`cubic`. Both profiles start at 80% of the corresponding box edge.
The cosine mask uses $n=4$ and the cubic CAP uses
$\eta=10^{-4}\,E_h/a_0^3$. The example selects SIL in a closed box or
with a mask, and SIA when a CAP is present. You can also select
Crank–Nicolson with `--integrator crank-nicolson`.

```bash
PYTHONPATH=. python examples/spherical/two_radial/non_bo_diatomic_fixed_axis_dynamics.py \
    --system 'HD+' --gauge velocity --r-absorber cubic --R-absorber cosine \
    --output-dir hd-plus-absorbed
```

Each run writes `final_state.npz` and `trajectory.npz`. The trajectory
contains the pulse, norm, field-free energy, and the electronic, total,
and induced axial dipole numerators. Radial densities `P_r` and `P_R`
are sampled at the initial and final times and every four accepted
steps by default. Use `--sample-interval` to change that stride.
The stored `r_weights` and `R_weights` integrate each marginal to
`norm[radial_density_steps]`. The densities and dipole numerators
retain the instantaneous norm.

## Compare with clamped bonds

Select spacings that cover the appreciable weight in the initial
$P(R)$. The command below also runs the one-radial solver at three
selected spacings.

```bash
PYTHONPATH=. python examples/spherical/two_radial/non_bo_diatomic_fixed_axis_dynamics.py \
    --system 'HD+' --clamped-R 1.75 2.0 2.5 --coulomb-method analytic \
    --integrator crank-nicolson --output-dir hd-plus-comparison
```

For each $R_i$, the example puts the nuclei at $c_A R_i\hat z$ and
$c_B R_i\hat z$ using the ordered nuclear center scales, with D on
the negative side for HD+. It uses the electronic reduced mass
$\mu_r$ in both models. The shared electronic grid adds the distinct
source radii $\lvert c_A R_i\rvert$ and $\lvert c_B R_i\rvert$ as
internal element boundaries before either calculation. The example
matches the electronic absorber, angular cutoffs, Coulomb method,
and output times across these runs.

The one-radial code uses the bare electron charge $q_e=-1$. The
example scales its electric field or vector potential by
$s=\xi_r/q_e$ to match the Jacobi electronic coupling and uses the
same scale for the clamped induced dipole. The Coulomb charges have
their physical values. At a fixed $R_i$, the static nuclear term
cancels from the norm-referenced induced dipole. The vibrating
HD+ result retains the dynamical nuclear contribution
$\xi_R[\langle R\rangle_{\rm raw}(t)-\langle R\rangle_0N(t)]$.

Overlay the raw dipole time series and mark the selected geometries
on the time-dependent $P(R)$. Each clamped response has its own
ground-state reference.

```python
import matplotlib.pyplot as plt
import numpy as np

with np.load("hd-plus-comparison/trajectory.npz") as data:
    times = data["times"]
    norm = data["norm"]
    electronic = data["electronic_dipole_numerator"]
    induced_electronic = electronic - electronic[0] * norm / norm[0]

    fig, (dipole_ax, bond_ax) = plt.subplots(2, 1, figsize=(7, 6))
    dipole_ax.plot(times, data["induced_dipole_numerator"], label="Vibrating total")
    dipole_ax.plot(times, induced_electronic, "--", label="Vibrating electronic")
    for R, dipole in zip(data["clamped_R"], data["clamped_induced_dipole_numerator"]):
        dipole_ax.plot(times, dipole, label=f"Clamped at {R:g} bohr")
        bond_ax.axvline(R, color="0.65", linestyle=":")
    dipole_ax.set(xlabel="Time (a.u.)", ylabel="Induced dipole (a.u.)")
    dipole_ax.legend()

    bond_ax.plot(data["R"], data["P_R"][0], label="Initial")
    bond_ax.plot(data["R"], data["P_R"][-1], label="End of pulse")
    bond_ax.set(xlabel="R (bohr)", ylabel="P(R) (bohr$^{-1}$)")
    bond_ax.legend()
    fig.tight_layout()
    fig.savefig("hd-plus-comparison/dipole_and_bond.pdf")
```

The clamped traces measure the sensitivity of the electronic response
to bond length. On this HD+ demonstration grid, the initial mean bond
length was $1.945\,a_0$ and the interval $[1.75,2.5]\,a_0$ contained about
95% of the initial quadrature probability. The evolving $P(R,t)$
belongs to the vibrating-bond calculation. For a frozen-distribution
reference, sample every nuclear
DVR node with its initial probability weight $w_{R,j}P(R_j,0)$ and use
a common dipole reference. With the nuclear dynamical operators and
nuclear absorber removed, this construction is exact for matched DVR
Hamiltonians when each electronic trajectory starts from the normalized
slice of the two-radial state at that node. Then the frozen marginal is
$P(R_j,0)N_j(t)$, where $N_j(t)$ is the norm of the electronic trajectory
at that spacing. Averaging separately optimized clamped ground states
is an approximation to this construction.

## Application benchmark

The first application benchmark is the total one-photon H2+
photoionization cross section for the $\omega_0=0.9$ a.u. pulse
in Fig. 5.10(a) of Denis Jelovina's thesis. The reported pulse uses a
sine-square envelope, a duration of 1 fs, and an intensity of
$10^{12}\,\mathrm{W/cm^2}$. Start with the spectral region around the
central frequency. Match the field and spectral normalization, then
extract the cross section from energy-resolved probability flux and
check convergence of the radial boxes, angular cutoff, and absorber.
[Thesis, §5.4.1 and Fig. 5.10](https://hdl.handle.net/10486/683398)
