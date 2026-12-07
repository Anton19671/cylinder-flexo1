# Reddy physical full clamping

The current Reddy axial displacement is
U = u + z psi_x - 4 z^3 (psi_x+w_x)/(3 h^2).
For homogeneous CLAMPED at x=0,L, u=v=w=psi_x=psi_s=0
for every circumferential node. This still leaves
U = -4 z^3 w_x/(3 h^2). Full immobility of the end cross section
therefore requires w_x=0 as an additional essential trace.
The uniform angular w=0 trace also implies w_s=0.

Apply this existing-kinematics correction only to CLAMPED Reddy
in the variational reference and the two independent linear solvers.
No change to Reddy warping, masses, constitutive law, FSDT shear
factor, gradient functional, rank, time integrator or numerical method.
Free, simply supported, guided and symmetry Reddy boundaries retain
their previous meanings. The separately specified native
IMMOBILE_PARALLEL_ENDS research route is not redefined here:
its higher-order traces need a separate source-specific audit.
The actual derivative row is used; no adjacent-node zero substitute.

The correct literature comparison still requires the exact WQEM
end constraints, axial eigenfield identity and mesh convergence.
Do not infer m=1 from a first Fourier-sector branch.
