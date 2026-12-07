# Corrections and verification for Hongzhi Zhong's comments (7 December 2026)

## Corrections to the previous implementation

A re-examination revealed two inconsistencies in the earlier implementation. The classical linear Kirchhoff–Love model was based on an exact-thickness-metric formulation rather than the intended classical Koiter midsurface energy. It was replaced by the consistent linear Koiter membrane and bending formulation with consistent rotary inertia (06421bea19cfdbd5f7672b3f98621ffb9571715c). For the Reddy model, the clamped end condition did not impose the zero axial derivative of radial displacement required for immobility of the complete end cross-section. The missing slope constraint was added to the reference and independent linear routes (5cf05b787acd38957b5b6b4c62d71572c33a0c8e).

The numerical comparison also separates full-sector eigenvalues from retained global-mode candidates; no unreturned frequency is inferred or substituted.

## Response-oriented calculations

1. Circumferential convergence: FDM with fixed Nx=33 and Ns=13,17,21,33,49, for TE1 and TE4, unchanged Fourier basis. Compare n=5 first-sector candidates. Include square-grid convergence and Zhong's corresponding WQEM data separately; rectangular meshes are not matched to his square meshes.
2. Model differences: compare all seven theories, n=2–5, on the same square grid and after refinement, including Zhong's WQEM Fourier, WQEM Gauss–Lobatto, Abaqus S4R and Rawat. Distinguish finite-grid error, model difference, and cross-method discrepancy. Do not equate TE4 or Abaqus shell elements with an exact 3D solution.
3. Discrete solver consistency: use independent MVI-1–8 and FDM on matched meshes. Frequency equality does not imply continuous convergence. Use mass-subspace MAC from retained fields when available; distinguish missing or unverified mode identification.

New runs from ba8b31e94a84fb01081eb9f06596b808dac24dd1 use the corrected solver. The focused angular workflow introduces no change to physical or numerical solver code. A second 33x33 computation supplies an internal control for its fixed-axial sequence. Do not fill blank cells with old or interpolated results.
