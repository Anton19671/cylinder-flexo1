# Fresh Rawat numerical verification after solver corrections (2026-12-07)

This is a requested calculation matrix, NOT numerical results.
- Rawat cylinder: R=1 m, L=2 m, h=0.05 m, E=210 GPa, nu=0.3, rho=7850 kg/m3, C-C.
- Seven theories: KL, FSDT, Reddy, CUF TE1–TE4.
- Fourteen square grids: 13, 17, 21, 25, 33, 41, 49, 57, 59, 65, 69, 79, 81, 89.
- Nine independent methods: FDM and MVI-1–8. Requested: 7 x 14 x 9 = 882 combinations.
- Existing SBP42/Fourier circumferential operator. The exact full-sector scan is used only when the production FDM route provides it; unrestricted MVI remains independent. No interpolation, surrogate rank, or reuse of old results.
- Each result carries checkout SHA, CASE, status, measured solve time, frequencies, retained fields, and harmonic identification. A missing angular family is not filled from a different method. The first axial candidate is not an independently proven m=1.
- The original KL exact-metric approximation and the corrected linear Koiter midsurface formulation must not be mixed. See docs/CLASSICAL_KL_KOITER_20261207.md and the commits for Reddy clamped traces.
- Explicitly distinguish numerical grid convergence, differences between physical theories, and agreement between independent algorithms on the same discretization.
- Results not yet returned or outside the resource limits must remain blank in the scientific report.
