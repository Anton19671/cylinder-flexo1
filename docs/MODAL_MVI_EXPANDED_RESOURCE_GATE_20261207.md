# Candidate expanded modal MVI resource gate

Only the existing unrestricted fixed-rank Y/X modal solver is extended.
No changes to shell kinematics, K/M physics, constitutive laws, boundary
conditions, rank, eigenpair tolerance, static or transient integration.

The axis ceiling is 129 with odd angular node count. The projected
direction ceiling is 4096, with the old small-grid 1600 ceiling retained.
A 4 GiB estimated-working-set guard includes physical bases, projected
dense eigenmatrices, uniform end traces and overhead. This is an
engineering estimate, NOT measured memory or guaranteed available RAM.
Larger component/rank cases can be refused before allocation; no fallback
to FDM or Fourier-sector MVI is permitted. The 129 grid is rank-dependent.

The old mass projection is algebraically reassociated:
(BZ)^T Mq = Z^T (B^T Mq), avoiding a full nodal BZ matrix.

Two previously failing full-regression fixtures are corrected without
weakening the identity guard: synthetic CUF report includes FULL_3D;
native independent branch test constructs each model from raw material and
asserts rejection of a foreign bound material.

Passing preflight is not eigenfrequency, memory or performance validation.
