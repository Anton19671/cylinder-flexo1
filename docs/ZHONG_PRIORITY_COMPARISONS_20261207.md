# Priority comparisons for the 7 December questions

Complete the matched 13x13, 21x21, 33x33 square-grid FDM table for seven
theories first. KL and FSDT already have these meshes in run 47860065767;
TE1/TE4 33x33 are available in run 47867391721. Prioritize the other 13
square-grid cases independently, without altering any production model.
These cases overlap queued tasks in the original broad matrix; keep the
first verified result and use any later duplicate as reproducibility
control, not as another unique case.

The second job type reads the actual independently saved KL FDM and MVI
eigenfields on 13, 21, 33 grids from the original run. It verifies source
SHA, model, method, rank, grid, frequencies and harmonic metadata, and
uses the existing physical mass-subspace MAC comparator. No eigensolver
is called, and no FDM eigenfield seeds MVI. A successful comparison
establishes discrete modal consistency, not independent validation of
the continuous model or axial-mode identification. Missing or failed
comparisons must be explicitly reported.
