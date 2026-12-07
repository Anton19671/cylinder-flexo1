# Modal MVI seed mass assembly, second experiment

The first compact assembly validated all 112 matrix comparisons. Its first
full KL rank-one result at 17x17 (10 modes, job 146855701555) was:
FDM 1.192053271 s, classical MVI 13.843187025 s, compact MVI 11.632274577 s.
The entire solve improved 1.190x, although FDM remains 9.758x faster.

The admissible-start code still constructed B^T M B by individual full
mass actions, then projected those columns. Extracted this identical
reference calculation into seed_projected_mass; the normal solver still
uses the original columnwise expression. ExperimentalSeedMassMVI uses a
direct mass-only tensor contraction of the existing compact factors, with
unchanged physical inertia, constraint matrix, Cholesky/QR, seed plan and
acceptance. No stiffness calculation is required for this step.

Separate tests compare actual seed X spaces for all seven theories and
eight ranks (56 matrix comparisons) and independently run FDM and both
compact versions for KL/FSDT rank one/eight on the same runner. Report
matrix errors and complete solve times. No claimed acceleration before
CI results; no production backend switched, no previous workflow cancelled.
