# Rawat KL: independent metric-convention audit, 2026-12-07

Source: Zhong, preliminary computational results of Rawat's cylinder
20261207, Table 2, Fourier WQEM 33x33. The report states the geometry,
material and boundary conditions, but does not state the strain or kinetic
energy conventions. Therefore the following is a reproducible candidate
explanation, not an assertion about the collaborator's unseen source code.

Use x and s=R theta, H=1+z/R. The common KL ansatz is
U=u-z w_x, V=H v-z w_s, W=w. C-C imposes u=v=w=w_x=0.
The present solver retains physical strains

    e_x = u_x-z w_xx
    e_s = v_s+(w/R-z w_ss)/H
    gamma_xs = H v_x+u_s/H-z(1+1/H)w_xs

with plane-stress Q and volume measure H dx ds dz. The exact translational
and rotary velocity field uses the same ansatz. These expressions follow
directly from the linear cylindrical displacement gradient.

Alternative: use covariant strain components relative to the midsurface
basis, e_s_cov=H^2 e_s, gamma_cov=H gamma_xs, and keep only z^0,z^1.
This gives e=e0+z kappa, where

    e0 = (u_x, v_s+w/R, v_x+u_s)
    kappa = (-w_xx, 2v_s/R+w/R^2-w_ss, 2v_x/R-2w_xs)

Use midsurface Q, flat thickness measure dx ds dz for both K and M,
but retain the KL displacement ansatz in kinetic energy.
No fitted parameters. The resulting bilinear form is DIFFERENT from the
exact physical-metric model. Do not silently substitute it.

Independent polynomial Rayleigh-Ritz computation, 32 axial polynomials
per field, 80-point axial Gauss integration, 12-point thickness integration:

| n | Exact physical metric | FDM 81x81 | Midsurface covariant | Zhong |
|---|---:|---:|---:|---:|
| 2 |341.77690617|341.77700316|341.63557618|341.635570|
| 3 |269.03904513|269.03918183|268.74636898|268.746368|
| 4 |277.84359128|277.84372157|277.33216484|277.332166|
| 5 |354.18990028|354.19002360|353.49935783|353.499361|

Independent local calculations verified convergence from 12 to 32
polynomials and symmetric radial envelopes without interior sign changes.
Exact metric agrees with current FDM within 0.000137 Hz; alternative agrees
with WQEM within 0.0000063 Hz. Agreement is not proof of the collaborator's
implementation. Ask for explicit curvature expressions, thickness measure,
and inertia convention. No changes to production K/M or MVI.
