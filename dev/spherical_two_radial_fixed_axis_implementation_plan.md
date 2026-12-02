# Fixed-axis two-radial NBO implementation plan

## Scope and status

Steps 1–7 are complete. The aim is to compute stationary states and
laser-driven dynamics of H2+, HD+, and D2+ with a fixed molecular axis and
quantum motion along the bond. Start with serial FEM-DVR, an axis along laboratory
$z$, an axial electric field, and the electronic $m=0$ sector. Use Davidson
for the ground state and validate length gauge before adding velocity gauge.

Compare bond vibration with calculations at a single clamped bond length
for the same orientation. The approximation assumes negligible reorientation
over the preparation, pulse, and observation interval. Tilt, orientation
averaging, MPI, and energy-resolved breakup are follow-on milestones.
Jelovina’s thesis §3.1 gives the fixed-axis formulation for H2+. The
Appendix of Arteaga et al. uses radial nuclear motion and parallel
polarization for neutral H2.

## 1. Define the model and interface

Use the existing Jacobi coordinates. With the nuclei ordered as $A,B$, fix
$\mathbf R=\mathbf R_B-\mathbf R_A=R\hat z$ and measure $\mathbf r$ from the
nuclear center of mass. The grid coordinate is the physical separation
$R>0$. The nuclear positions relative to their center of mass are
$c_A R\hat z$ and $c_B R\hat z$, with

```math
c_A=-\frac{m_B}{m_A+m_B},\qquad c_B=\frac{m_A}{m_A+m_B}.
```

Reuse [DiatomicIonParameters](../grid_tdse/spherical/two_radial/diatomic.py)
for the reduced masses, charges, center scales, and CODATA selection.
Use the production order for HD+, with D at negative $z$ and H at positive
$z$. Record the axis and ordered nuclei in state metadata.

In the reduced-radial convention the wavefunction is

```math
\Psi(\mathbf r,R,t)
=\frac{1}{rR}\sum_{\ell=|m|}^{\ell_{\max}}
  \psi_{\ell m}(r,R,t)\,Y_{\ell m}(\hat{\mathbf r}),
\qquad
\psi_{\ell m}(r,R,t)=\sum_{i,j}c_{\ell m,ij}(t)f_i(r)g_j(R).
```

The $f_i$ and $g_j$ belong to independent FEM-DVR grids. The reduced
amplitudes carry the measure $dr\,dR$. In the scalar vibrational convention
with measure $dR$ for the unreduced nuclear coordinate, the wavefunction
is $R\Psi$. Both conventions give the same stored amplitudes and
quadrature norm.

Proposed public selection is `nuclear_motion="fixed_axis"` on the serial
diatomic ground-state and TDSE entry points, with model-specific classes
behind it. Preserve the rotating default and its `wf_representation` choices.
Accept independent radial grids and `l_max`, with `m=0` for the first scope.
Derive `lambda_max=2*l_max` and `mu_max=0` by default. Rotational cutoffs and
nuclear-exchange sector selectors are meaningful in the rotating model.

`FixedAxisDiatomicIonSpec` is available from
`grid_tdse.spherical.two_radial`. It validates the inputs and records the
physical convention, electronic channels, and resolved multipoles in
JSON-compatible model metadata. Both serial high-level entry points select
this model with `nuclear_motion="fixed_axis"`.

The legacy prototype `XH_nBO_rDVR/XHplus/3D/uncoupled_fixed_z_ncm.py`
demonstrates the fixed-axis Coulomb action. Its second grid stores the
half-separation $R/2$, with corresponding factors in the nuclear kinetic
energy and repulsion. It uses the bare electron mass. Match these
conventions explicitly when comparing numerical results with that script.

## 2. Build the field-free Hamiltonian

```math
H_0 =
-\frac{1}{2\mu_r}\left(\partial_r^2-\frac{\hat L_e^2}{r^2}\right)
-\frac{1}{2\mu_R}\partial_R^2
+\frac{1}{R}
-\sum_{a=A,B}\frac{1}{|\mathbf r-c_aR\hat z|}.
```

The nuclear kinetic action is the scalar second derivative. In the rotating
code, `l2_max=0` averages the electronic potential over nuclear angles and
retains its monopole. In the fixed-axis model, evaluating the nuclear
harmonics at $\hat{\mathbf R}=\hat z$ retains $\mu=0$ at every allowed
multipole order.

- Build $W_\lambda(r_i,R_j)$ with the existing
  [two-grid FEM-DVR Poisson multipoles](../grid_tdse/spherical/two_radial/coulomb.py).
  These already include $4\pi/(2\lambda+1)$, the signed center factors and
  charges, and have the source quadrature weights removed.
- Build the angular table using
  $Y_{\lambda0}(\hat z)\langle\ell'm|Y_{\lambda0}^*|\ell m\rangle$.
  Retain even $\lambda$ for H2+ and D2+, and both parities for HD+.
  Combine these coefficients with the radial tables using the retained
  multipole row indices.
- Reuse the [radial actions and sparse multipole kernel](../grid_tdse/spherical/two_radial/hamiltonian.py)
  with the dedicated angular table. A singleton second angular index can
  adapt the existing compact kernel. Keep it private to the model and
  expose the state as $(N_\ell,N_r,N_R)$. Start with the global radial
  operators and qualify element-local application against them.
- Use the existing grid-lib Gaunt, FEM-DVR, and Poisson interfaces for the
  first scope.

**Acceptance.** Check weighted Hermiticity and compare the matrix-free
action on complex test states with a small dense assembly. With the
analytic radial kernel, compare independent angular integrals of the
two-center potential against the multipole table for all three ions.
Include $r=|c_a|R$, using electron–nucleus distance as the integration
variable to cancel the angular quadrature singularity. Verify the
production Poisson kernel against the matched rotating reference below.

`FixedAxisDiatomicIonSpec.build()` prepares the weighted representation.
Use `representation.hamiltonian()` to apply the matrix-free operator to an
array of shape `(n_channels, n_r, n_R)`. The complete electronic basis has
`l_max + 1` channels. Poisson is the default Coulomb method, and the
analytic method is available for comparison. Regression
tests cover the dense and independent angular-quadrature references,
weighted Hermiticity, radial kernel agreement, and the rotation-corrected
Poisson comparison for all three ions.

## 3. Verify the reduction and prepare stationary states

1. **Rotating $L=0$ reference.** Match the radial grids, masses, Coulomb
   method and cutoffs, and electronic channel sets. The rotating coupled
   channels are $(\ell,\ell,0,0)$. At $\hat{\mathbf R}=\hat z$ their
   harmonics become $(-1)^\ell Y_{\ell0}(\hat{\mathbf r})/\sqrt{4\pi}$
   in the standard Clebsch–Gordan convention. With the phase map
   $Ua_\ell=(-1)^\ell a_\ell$, the operator check is

   ```math
   U H_{L=0} U^\dagger =
   H_{\mathrm{fixed}}+
   \mathrm{diag}_{\ell,R}\!\left[\frac{\ell(\ell+1)}{2\mu_R R^2}\right].
   ```

   For the homonuclear ground states use positive spatial exchange
   on the rotating side and even $\ell$ on the fixed-axis side.
   For HD+ retain both parities. This comparison is field-free.
   An axial dipole can couple the rotating $L=0$ block to other $L$ blocks.
2. **Clamped-$R$ reference.** Omit $T_R$ in a test and compare selected
   $R$ slices with the one-radial electronic Hamiltonian. Include
   $1/R$ for total energies. Match the electronic grid, finite electronic
   reduced mass, signed center locations, and multipole convention.
   For an exact discrete comparison use the analytic radial kernel on
   both sides and choose the one-radial element boundaries to include
   the source radii.

Expose the existing weighted Davidson solver. Start with the one-body
spectral preconditioner through the compact adapter where compatible.
Field-free H2+ and D2+ ground states can use even electronic $\ell$.
Use the complete fixed-$m$ sector for HD+. Embed an initial state into
the dynamics basis by its electronic channel labels and include both
parities during the pulse.

**Acceptance.** Check the corrected rotating comparison to numerical
precision. For each ion, reproduce the lowest dense eigenpair on a small
grid and report its weighted residual and norm. As a representative
larger check use $r=[0,4,8,12,16]\,a_0$ with 11 points per element,
$R=[0,4,8]\,a_0$ with 15 points per element, and $\ell_{\max}=2,4,6$.
Report energy, Davidson iterations, and $P(r)$ and $P(R)$. Vary the two
radial grids and the angular cutoff independently for convergence studies.

### Step 3 results

`NonBornOppenheimerDiatomicIonGroundState(..., nuclear_motion="fixed_axis")`
selects the Davidson solver. It defaults to the one-body spectral
preconditioner and uses the one-body product as its initial guess.
H2+ and D2+ use compact even-$\ell$ storage for the solve. HD+ retains both
parities. The result provides the final state, convergence diagnostics,
and both probability densities. Use `result.embed_into(target)` to copy
the state into a compatible fixed-axis representation with additional
channels while preserving its norm.

The rotation-corrected Poisson comparison, the analytic clamped-$R$
comparison at $R=2\,a_0$, and the small-grid dense ground-state comparison
passed for all three ions. The clamped comparison matched the finite
electron mass and the analytic multipole kernel in the two implementations.

The representative check used the grids above (39 active $r$ points
and 27 active $R$ points), CODATA 2022, global radial application, and the
Poisson Coulomb kernel. Each entry gives the energy in hartree and the
number of Davidson iterations. The largest weighted residual was
$9.67\times10^{-9}$, and both radial marginals integrated to unity.

| Ion | $l_{\max}=2$ | $l_{\max}=4$ | $l_{\max}=6$ |
| --- | ---: | ---: | ---: |
| H2+ | −0.577004359656 (101) | −0.588441861108 (106) | −0.591419651319 (118) |
| HD+ | −0.571862573698 (105) | −0.588499575984 (115) | −0.593945198267 (122) |
| D2+ | −0.578803492378 (99) | −0.590089222113 (108) | −0.592910424168 (114) |

These values characterize the specified finite grids and angular cutoffs.

## 4. Add axial length-gauge dynamics

Follow the existing [Jacobi dipole conventions](../docs/two_radial_dipole_interaction.md).

```math
D_z=\xi_r r\cos\theta_r+\xi_R R,\qquad
H_{\mathrm{int}}^{(L)}(t)=-E_z(t)D_z.
```

Reuse the electronic fixed-$m$ dipole and add multiplication by $R$ for
the stretch term. The electronic action preserves $m$ and couples
$\ell$ to $\ell\pm1$. The stretch term vanishes for H2+ and D2+.
With the production D-to-H direction, $\xi_R$ for HD+ is positive.
Accept compatible prepared states in addition to a Davidson ground state.

Use `RealTimePropagator` with a closed box and short iterative Lanczos (SIL)
first. Use Crank–Nicolson as a second small-grid propagation check.
An initial weak-pulse test can use `SineSquareLaser` with $E_0=0.001$ a.u.,
$\omega=0.057$ a.u., one optical cycle, and phase zero. Use a fixed output
timestep and repeat with the step halved. Extend the final time to the
first timestep at or after the end of the pulse.

**Acceptance.** Verify field-free norm, energy, and stationary-state phase.
Check $\Delta m=0$, the electronic dipole selection rule, and the
internuclear field term independently for all three ions. Compare the
weak-pulse trajectory against independent dense time propagation on a
small grid and check convergence under timestep refinement.

### Step 4 results

Use `NonBornOppenheimerDiatomicIonTDSE(..., nuclear_motion="fixed_axis")`
with `field_gauge="length"`. The default integrator is `"sil"`. Use
`"crank-nicolson"` to select the implicit method. Supply the full-basis
array or a compatible fixed-axis Davidson result as `initial_state`.
Use `initial_state_policy="compute"` to solve for and embed the ground
state before propagation. The array's normalization is preserved in the
closed box. The `dipole(state)` action applies the physical internal
$D_z$, and `hamiltonian(state, time)` applies $H_0-E_z(t)D_z$.

For each ion, the electronic dipole matched the $Y_{\ell 0}$
recurrence and coupled only adjacent $\ell$ at fixed $m=0$. The
independent stretch check gave a positive $\xi_R$ for D-to-H and
zero for H2+ and D2+. Field-free SIL preserved the norm and energy
and reproduced the phase $\exp(-iE_{\mathrm{gs}}t)$ for all three ground states.

The weak-pulse checks used $r=[0,2,5]\,a_0$ and $R=[0,1,4]\,a_0$ with
three points per element for both coordinates and $\ell_{\max}=2$.
The table reports maximum quadrature-weighted state errors, including
phase, at common output times against dense DOP853 propagation.
Each test used one sine-square cycle with field amplitude $0.001$ a.u.
and extended to the first coarse output time after the pulse.

| Integrator | Ion | Carrier frequency (a.u.) | Timesteps (a.u.) | Coarse error | Fine error |
| --- | --- | ---: | --- | ---: | ---: |
| SIL | H2+ | 0.057 | 0.5, 0.25 | $1.21\times10^{-6}$ | $3.02\times10^{-7}$ |
| SIL | HD+ | 0.057 | 0.5, 0.25 | $1.30\times10^{-6}$ | $3.26\times10^{-7}$ |
| SIL | D2+ | 0.057 | 0.5, 0.25 | $1.21\times10^{-6}$ | $3.02\times10^{-7}$ |
| Crank–Nicolson | HD+ | 0.57 | 0.125, 0.0625 | $3.97\times10^{-3}$ | $9.93\times10^{-4}$ |

Halving the timestep reduced the trajectory errors by a factor of about
four. This checks timestep convergence on the chosen finite basis.

## 5. Add velocity gauge

```math
H_{\mathrm{int}}^{(V)}(t)=
-A_z(t)\left(\frac{\xi_r}{\mu_r}p_{z,r}+\frac{\xi_R}{\mu_R}p_R\right),
\qquad p_R=-i\partial_R.
```

Use the existing global-phase convention for the spatially uniform
$A_z^2$ term and reuse the electronic momentum action. For $p_R$, use
the first derivative on the reduced FEM-DVR grid with the same
Dirichlet endpoints as $T_R$. Check the weighted skew-adjointness of
the derivative. The scalar nuclear momentum has no $1/R$ term.

**Acceptance.** Verify the HD+ stretch momentum separately from the
electronic term. Drive both gauges with $E_z=-\dot A_z$ and start with a
pulse with $A_z=0$ at both endpoints. Compare physical observables and
gauge-transformed states after accounting for the scalar phase.
Establish consistency under radial, angular, and timestep refinement.
Finite-grid derivative and angular-projection errors can produce
differences at fixed cutoffs.

### Step 5 results

Use `field_gauge="velocity"` with profiles that return $A_z(t)$. The
physical dipole operator is available in both gauges. See the
[fixed-axis gauge convention](../docs/two_radial_dipole_interaction.md#fixed-molecular-axis)
for the spatial and scalar phase factors. Davidson initialization
requires $A_z(t_0)=0$. A supplied array can already be in the desired
gauge at a nonzero initial vector potential.

The manufactured scalar derivative agreed with the polynomial
derivative at every internuclear node, including the inter-element
bridge. The regression checks the HD+ stretch contribution independently
and verifies that it vanishes for H2+ and D2+. The global and element-local
velocity actions agreed, and the weighted derivative and Hamiltonian
passed skew-adjointness and Hermiticity checks, respectively.

The HD+ ground-state comparison used SIL with $A_z(t)=0.05\sin^2(\pi t/8)$
on $0\le t\le8$ a.u., zero outside, and $E_z=-\dot A_z$. The FEM-DVR
element boundaries were $r=[0,1,2,4,8,12]\,a_0$ and $R=[0,1,2,4,8]\,a_0$.
The table gives the weighted state differences after applying the inverse
spatial and scalar phases. The spatial phase was projected by
Gauss–Legendre quadrature. The timestep was $0.125$ a.u. and the
Krylov tolerances were $10^{-11}$ relative and $10^{-13}$ absolute,
with a maximum dimension of 30.

| $\ell_{\max}$ | Points per element in both grids | Max. state difference | End-of-pulse state difference | Max. $D_z$ difference (a.u.) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 5 | $4.78\times10^{-3}$ | $4.19\times10^{-3}$ | $3.35\times10^{-3}$ |
| 4 | 3 | $5.68\times10^{-4}$ | $1.56\times10^{-4}$ | $1.41\times10^{-4}$ |
| 4 | 5 | $1.06\times10^{-3}$ | $3.56\times10^{-4}$ | $3.58\times10^{-4}$ |
| 4 | 7 | $1.06\times10^{-3}$ | $3.28\times10^{-4}$ | $3.51\times10^{-4}$ |
| 6 | 5 | $4.30\times10^{-4}$ | $4.26\times10^{-5}$ | $4.53\times10^{-5}$ |

At $\ell_{\max}=6$ with five points per element, the maximum difference
in $\langle R\rangle$ was $3.06\times10^{-8}\,a_0$. The norm drift across
the comparisons was at most $1.1\times10^{-13}$. At $\ell_{\max}=4$ with
five points per element, the corrected endpoint errors for H2+ and D2+
were $1.24\times10^{-3}$ and $1.06\times10^{-3}$, respectively.
For HD+, the gauge differences decreased with angular refinement and
were nonmonotone under radial order refinement at $\ell_{\max}=4$.
With five points per element and $\ell_{\max}=4$, reducing the SIL
timestep from $0.5$ to $0.125$ a.u. left the gauge discrepancy close to
$10^{-3}$.

A separate timestep study used the same HD+ ground-state pulse with
$\ell_{\max}=4$ and three points per element. SIL used a maximum Krylov
dimension of 70 and zero internal refinements. At $\Delta t=0.5,0.25,0.125$
a.u., the maximum state differences from a $\Delta t=0.0625$ reference
in the same gauge were $2.91\times10^{-4}$, $6.90\times10^{-5}$,
$1.38\times10^{-5}$ in length gauge and $3.60\times10^{-4}$,
$8.23\times10^{-5}$, $1.64\times10^{-5}$ in velocity gauge.

A smooth HD+ packet provided a second radial check at fixed $\ell_{\max}=4$.
The initial electronic $s$ channel was a product of Dirichlet factors
$\sin(\pi r/12)\sin(\pi R/8)$ and Gaussians centered at $r=6.5\,a_0$ and
$R=2.5\,a_0$, with widths $1\,a_0$ and $0.55\,a_0$ in the convention
$\exp[-(x-x_0)^2/(2\sigma^2)]$. The pulse had the same sine-square vector
potential form with $T=2$ a.u. and peak $A_z=0.02$ a.u. at a timestep of
$0.03125$ a.u. On the same element boundaries, increasing from three to
five to seven points per element reduced the corrected endpoint state
difference from $7.91\times10^{-5}$ to $3.46\times10^{-5}$ to
$2.32\times10^{-5}$.

## 6. Qualify absorbers, observables, and restart

- Reuse [TwoRadialAbsorbingBoundaries](../grid_tdse/spherical/two_radial/absorbing_boundaries.py)
  for independent $r$ and $R$ profiles. Apply masks after accepted steps
  and validate SIA or Crank–Nicolson for the Hamiltonian with a CAP.
  Check reflection over the outgoing electron and nuclear packet
  energies relevant to the application.
- Sample norm, field-free energy, electronic and total axial dipole,
  and radial marginals $P(r)$ and $P(R)$ with a fixed-axis observable
  evaluator. Provide a configurable marginal sampling interval. Store
  raw numerators without renormalizing the propagated state. Compute
  the induced dipole numerator by subtracting the reference conditional
  dipole times the instantaneous norm $N(t)=\langle\Psi(t)|\Psi(t)\rangle$.
  Use the prepared state as the default dipole reference. Conditional
  values can be obtained by dividing by the saved norm in postprocessing.
- Save the final state and use the shared rolling-checkpoint mechanism.
  Use a distinct fixed-axis identity in both state and representation
  metadata. Include the axis, ordered isotopes, physical parameters,
  grids, channels, and Coulomb convention. Include gauge, field,
  integrator, and absorber in exact-resume metadata. Check the model
  identity even when a rotating and fixed-axis state have the same
  array shape.

**Acceptance.** Both marginals integrate to the stored norm. Verify
uninterrupted versus restarted trajectories and samples, and reject
cross-model loading and restart. Test norm behavior with the two
absorbing boundaries separately and together. Run the existing rotating
state and checkpoint tests for compatibility.

### Step 6 results

The fixed-axis TDSE accepts `mask_r`, `mask_R`, `cap_r`, and `cap_R`.
Each coordinate accepts one absorber. Masks act after accepted steps,
and CAPs enter the Hamiltonian with either SIA or Crank–Nicolson.
The six one- and two-coordinate mask and CAP norm checks matched the
corresponding constant-absorber decay laws. A mixed $r$ mask and $R$ CAP
also reduced the norm under Crank–Nicolson.

The result stores `norm_history`, `energy_numerator`,
`electronic_dipole_numerator`, `total_dipole_numerator`, and
`induced_dipole_numerator` at each time. The field-free energy excludes
the CAP and external field. All numerators use the propagated state
with its instantaneous norm. The induced dipole is
$D_{\rm tot}(t)-D_{\rm ref}N(t)$, where $D_{\rm ref}$ defaults to the
prepared state's conditional total dipole. Supply `dipole_reference`
to set it explicitly. At every sampled marginal time, quadrature of
each density equals $N(t)$.

`radial_probability_interval` specifies a stride in accepted steps.
The default is one, and `None` disables marginal sampling. A positive
stride retains the initial and final marginals and the requested
intermediate samples. Access them with `radial_density_r`,
`radial_density_R`, and `radial_density_times`.

Use `final_state_path` to save the final wavefunction and
`load_fixed_axis_diatomic_state` to prepare a subsequent run. The
snapshot records the physical and representation identities, accepted
time, norm, and propagation metadata. When the snapshot records a
vector potential, the target run must use the same potential at its
initial time. Length gauge corresponds to zero for this check.

Use `checkpoint_path` and `checkpoint_interval` for a rolling
checkpoint. To resume an interrupted run, construct the same TDSE
configuration with `initial_time=checkpoint.current_time` and call
`resume(checkpoint)`. The checkpoint supplies the wavefunction,
accumulated samples, and original dipole reference, so the resumed
constructor needs no separate initial state. Exact restart validates
the physical and representation identities, absorber values, sampling
stride, and integrator settings. It checks the deterministic field
profiles at the original stage's midpoint and possible Krylov substep
nodes. An interrupted velocity-gauge run with a mask and a CAP
reproduced the uninterrupted final state, norms, and both dense and
sparse samples to numerical precision. Rotating archives and checkpoints
with the same array shape were rejected.

### Absorber reflection check

Independent one-coordinate free radial packets probed reflection at the
outer layers on the same Dirichlet FEM-DVR discretization. The masses were
the HD+ electronic and internuclear reduced masses. The propagation used
sparse direct Crank–Nicolson with either a CAP in the Hamiltonian or a
cosine mask applied after each full step. The packets started with unit
quadrature norm, Gaussian amplitude proportional to
$\exp[-(x-x_c)^2/(2\sigma^2)]$ and outward momentum
$\sqrt{2\mu E}$. A negative image imposed the Dirichlet condition at zero.

| Coordinate | $x_c$ | $\sigma$ | Layer onset | Box edge | Reference box edge | Element width | Timestep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Electronic $r$ | 48 | 12 | 112 | 136 | 320 | 4 | 0.1 |
| Internuclear $R$ | 13 | 2.2 | 25.5 | 33 | 90 | 1.5 | 1 |

Lengths are in bohr and timesteps are in atomic units. Both grids used
11 points per element, with fixed element widths across the small and
reference boxes. The mask was `RadialCosineMask(r0=onset, n=4)`, the
cubic CAP used $\eta=10^{-4}$ hartree per bohr cubed, and the
Manolopoulos CAP used the corresponding reduced mass. Each run ended near
the first return of the unabsorbed hard-wall packet center to 56 bohr for
$r$ or 12 bohr for $R$. The table gives the reflected return proxy
$Q=\|\psi_{\rm short}-\psi_{\rm reference}\|^2_{x<\rm onset}$.
Subtracting the reference state removes the remaining incoming and
outgoing background tails in the interior.

| Coordinate | Packet energy (hartree) | Cosine mask $Q$ | Cubic CAP $Q$ | Manolopoulos CAP $Q$ |
| --- | ---: | ---: | ---: | ---: |
| $r$ | 0.05 | $9.05\times10^{-2}$ | $2.40\times10^{-2}$ | $4.75\times10^{-3}$ |
| $r$ | 0.2 | $9.51\times10^{-4}$ | $9.37\times10^{-6}$ | $1.72\times10^{-5}$ |
| $r$ | 0.5 | $2.13\times10^{-6}$ | $1.71\times10^{-9}$ | $9.53\times10^{-7}$ |
| $R$ | 0.001 | $1.44\times10^{-1}$ | $1.13\times10^{-2}$ | $3.66\times10^{-4}$ |
| $R$ | 0.005 | $2.10\times10^{-3}$ | $4.47\times10^{-8}$ | $6.28\times10^{-7}$ |
| $R$ | 0.02 | $8.02\times10^{-7}$ | $3.05\times10^{-8}$ | $2.70\times10^{-8}$ |

The hard-wall return was $Q=0.94$–$1.00$. At the lowest electronic energy
the final norms for cosine, cubic, and Manolopoulos were 0.0918, 0.0260,
and 0.00633. At the lowest nuclear energy they were 0.145, 0.0126, and
0.00156. Halving the timestep, increasing to 13 points per element, and
setting $n=8$ to preserve the mask damping rate changed $Q$ by less than
0.1% relative in the first five energy cases. The small $R$-return signal
at 0.02 hartree was more sensitive to resolution. With 17 points per
element and $\Delta t=0.125$ a.u., its values were $5.28\times10^{-7}$
for the mask, $8.43\times10^{-12}$ for the cubic CAP, and
$1.04\times10^{-8}$ for Manolopoulos. These differed by less than 0.2%
from the results with 15 points per element and $\Delta t=0.25$ a.u.
The mask exponent was scaled inversely with the timestep in the
refinement. These results characterize these free outgoing packets and
their chosen layers. Molecular propagation adds channel coupling and
Coulomb forces.

## 7. Publish a serial example and select an application benchmark

Add an example under `examples/spherical/two_radial/` that selects the
isotope, prepares a Davidson ground state, and propagates a short
axial pulse with optional absorbers. Document the grid and pulse
parameters and show how to compare the dipole and $P(R)$ with one-radial
calculations at selected clamped spacings. The first scope is complete
when the stationary and both gauge checks pass for all three ions.

For a later H2+ photoionization benchmark, Jelovina’s thesis §5.4,
Fig. 5.10, reports one-photon cross sections for 1 fs pulses at
$10^{12}\,\mathrm{W/cm^2}$. Match the pulse convention, extraction
method, masses, and thresholds before comparing absolute cross sections.

### Step 7 results

The [serial example](../examples/spherical/two_radial/non_bo_diatomic_fixed_axis_dynamics.py)
and [usage guide](../docs/spherical_two_radial_fixed_axis_dynamics.md)
cover Davidson ground-state preparation, the matched axial pulse in both
gauges, independent absorbers, and comparison with one-radial trajectories.
Use the guide's clamped-bond command to overlay the dipoles and mark the
chosen spacings on $P(R)$.

The final stationary and gauge check used the Step 5 pulse, the same
radial element boundaries, five points per element on both grids, and
the Poisson Coulomb kernel. The retained electronic space had $m=0$ and
$\ell_{\max}=6$. Both SIL propagations for each ion used the same
weighted Davidson ground state and a timestep of $0.125$ a.u. The
endpoint errors are weighted state differences after removing the
scalar gauge phase. Norm drift stayed below $5\times10^{-14}$.

| Ion | Davidson energy ($E_h$) | Weighted residual | Endpoint difference at $\ell_{\max}=2$ | Endpoint difference at $\ell_{\max}=6$ | Maximum dipole difference at $\ell_{\max}=6$ (a.u.) |
| --- | ---: | ---: | ---: | ---: | ---: |
| H2+ | −0.594402165395 | $6.61\times10^{-10}$ | $6.14\times10^{-3}$ | $3.60\times10^{-4}$ | $4.39\times10^{-4}$ |
| HD+ | −0.592214455128 | $6.30\times10^{-10}$ | $4.19\times10^{-3}$ | $4.26\times10^{-5}$ | $4.53\times10^{-5}$ |
| D2+ | −0.596208502263 | $3.91\times10^{-10}$ | $5.76\times10^{-3}$ | $3.00\times10^{-4}$ | $3.44\times10^{-4}$ |

The selected follow-up benchmark is the $\omega_0=0.9$ a.u. total
one-photon H2+ cross section in Fig. 5.10(a). The comparison requires
spectral flux extraction and its photon normalization.
[Jelovina thesis, §5.4.1](https://hdl.handle.net/10486/683398)

## References

1. D. Jelovina, *A full dimensional discrete variable representation of
   H2+ and H2 photoionization*, doctoral thesis, Universidad Autónoma de
   Madrid (2017), §§3.1, 3.7.3, 5.2, and 5.4.
   [Repository record](https://hdl.handle.net/10486/683398)
2. D. Jelovina, J. Feist, F. Martín, and A. Palacios, *New J. Phys.* **20**,
   123004 (2018). [Author-hosted article](https://johannesfeist.eu/pubs/NewJPhys_20_123004.pdf)
3. K. Arteaga, J. Feist, D. Jelovina, F. Martín, and A. Palacios,
   *Phys. Rev. Lett.* **133**, 123201 (2024), Appendix.
   [Article](https://doi.org/10.1103/PhysRevLett.133.123201)
