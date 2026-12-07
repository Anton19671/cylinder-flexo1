# Rawat: separate axial and circumferential refinement

The fixed-axial circumferential study (run 47867391721) resolved the first
question from Zhong's 7 December letter. All ten FDM jobs completed.
At Nx=33, the n=5 frequencies on Ns=13,17,21,33,49 are 383.610962 Hz
(TE1) and 351.178345 Hz (TE4) to six decimal places. These are first-sector
candidates, not independently matched experimental or FEM eigenfields.

The follow-on study keeps Ns=17 and refines Nx=13,21,49,59 (both
theories), and Nx=65,81,89 (TE1). Reuse the already computed 33x17
baseline; 17x17 is part of the existing square matrix. TE4 Nx>62
exceeds the existing 900 axial-DOF Fourier-block resource gate and is not
silently sent to a different eigensolver. This schedule changes no
production solver. Compare n=2,3,4,5 and the n=5 TE1–TE4 difference.

Keep the matched square meshes 13x13, 21x21, 33x33 in the main comparative
tables with Zhong's two WQEM schemes. Rectangular refinement is a
separate test of longitudinal truncation error and must not be presented
as a matched WQEM discretization. Use signed and absolute relative
frequency differences and actual measured solver times. No values are
interpolated. The old 882-case workflow is unchanged.
