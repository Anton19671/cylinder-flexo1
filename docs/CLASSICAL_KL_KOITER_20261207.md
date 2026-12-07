# Candidate classical KL: linear Koiter midsurface

References: Ciarlet, Acta Numerica 10 (2001) 103-214,
doi:10.1017/S0962492901000022; Ciarlet & Mardare, CR Math. 356
(2018) 1243-1250, doi:10.1016/j.crma.2018.09.007.

For x,s=R theta and outward w,
e0=(u_x,v_s+w/R,u_s+v_x);
kappa=(-w_xx, -w_ss+2v_s/R+w/R^2, -2w_xs+2v_x/R).
The classical energy is 1/2 times e0^T(hQ)e0 + kappa^T(h^3 Q/12)kappa,
where Q is the isotropic plane-stress engineering strain matrix.
This is the linearized metric and curvature energy, not an empirical
correction of a frequency. The selected consistent rotary inertia uses
the KL displacement u(z)=q+z(-w_x,v/R-w_s,0) with flat thickness measure;
m0=rho*h,m1=0,m2=rho*h^3/12. Retaining rotary inertia is an explicit
dynamic modeling choice, separate from the classical static theory.

The candidate changes only uncoupled homogeneous LINEAR KL. The shared
weak action, reference mass, modal projected K/M, viscous weak action,
native strong and native MVI inertia and independent linear model
thickness tensors use the same formulation. The old exact metric kernel
is retained for G3D/Gz and VK/GL, and explicit historical diagnostics.
No change to rank, grid operators, supports, or time integrators.
VK/GL linearization at zero is still the exact metric model; a unified
nonlinear Koiter extension has NOT been derived. FSDT/Reddy/CUF unchanged.
Shell stress recovery is e0+z*kappa in the midsurface frame, not certified
physical 3D strain/traction at R+z. The deformation gradient is geometric
diagnostic data. Summary carries shell_formulation and recovery label.
Historical plane-stress diagnostic tangent tests explicitly target the
old exact metric formulation. Historical monkeypatch studies need review.

Do not merge until physical regression, modal branch tests, recovery,
static and transient comparisons are checked. The expanded MVI resource
gate is inherited from 32008e52; low-rank spectral completeness remains
a distinct issue.
