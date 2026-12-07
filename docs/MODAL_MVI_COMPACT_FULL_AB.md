# Full-solve A/B: new MVI assembly versus old MVI and FDM

The separate matrix-only test passed all 16 KL and all 16 FSDT checks at
17x17 (run 47881196123). The first full-solution comparison uses these
two theories, ranks 1-8, and ten retained modes. All three independent
solves run in the same CI job with one BLAS thread, the same physical
CASE, mesh, eigen tolerances, and unchanged MVI seed plan.

The experimental wrapper is local to the benchmark process: regular
unrestricted mechanical X/Y bases carry their one-dimensional factors
to DirectModalAssembly. Original dense physical basis operations,
temporary initial Fourier conditioning, acceptance, and the original
production path remain unchanged. The dense basis is still materialized
for those operations, so the matrix-only memory saving must not be
advertised as total solver memory reduction. No FDM output initializes
MVI. The frequency comparison verifies equal harmonic multiplicities
and compares frequencies within each harmonic. Report actual full-solve
wall time, old/new speedup, new/FDM ratio and frequency errors, not an
extrapolation from matrix assembly time. FDM agreement is recorded
separately, rather than substituted for MVI equivalence.
