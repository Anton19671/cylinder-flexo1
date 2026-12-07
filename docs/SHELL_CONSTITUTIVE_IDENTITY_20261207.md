# Classical shell constitutive correction and identity gates

Scope: existing KL, FSDT, Reddy and CUF TE1–TE4. No replacement of trial
spaces, numerical method, rank, time integrator, or thickness kinematics.
For uncoupled elastic KL/FSDT/Reddy, eliminate transverse normal stress
from isotropic St Venant–Kirchhoff energy by Schur complement. The
in-plane modulus is E/(1-nu^2), coupling E nu/(1-nu^2), shear G.
FSDT shear correction remains unchanged (not yet justified against a
matched source); Reddy end constraints and finite-rotation director
formulation require separate review. No fitting to WQEM frequencies.

The material is frozen and bound to the exact shell theory; rebinding a
FSDT material to Reddy or a CUF material to another order is rejected.
Local energy, stress and proportional Kelvin–Voigt stress share the
same law. Standalone material calls with no shell theory still mean
the original 3D constitutive law. When ell, dielectric or flexoelectric
coupling is active, the existing full G3D/Gz energy is unchanged;
a coupled plane-stress reduction is NOT claimed. CUF retains 3D
constitutive law for all orders. Modal results record the actual law
and reject a returned theory or method different from the prepared one.
Historical 3D diagnostic scripts explicitly use a diagnostic-only
legacy tangent; no legacy 3D toggle is added to the production CASE.

Regression gates compare the reduced tensor with both independent
linear solvers, test energy/stress/viscosity consistency and verify
unchanged active G3D/Gz material values. Benchmark runs remain
first Fourier-sector candidates until axial mode identity is validated.
Do not treat passing unit tests as publication-grade validation.
