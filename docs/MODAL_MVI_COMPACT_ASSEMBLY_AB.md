# Experimental compact MVI assembly (Rawat, December 2026)

Transfer the assembly principle from sandwich, not its plate physics.
The existing constrained X/Y builders can now optionally return their exact
one-dimensional columns instead of a dense two-dimensional physical basis.
DirectModalAssembly precomputes the weighted one-dimensional derivative
integrals and constant physical local stiffness/inertia for the CASE.
It contracts those integrals with the actual X/Y factors in component blocks,
reusing exactly identical factors. No full nodal K/M and no approximate
rank reduction are used. The production solver still uses its original
dispatcher and convergence checks. Initial-harmonic conditioning and small
general trace-mixed bases are not changed in this first experiment.

The dedicated 17x17 matrix-only benchmark covers 7 theories, 8 ranks,
both X/Y halfsteps (112 comparisons). It compares the dense basis, full
projected K/M, and selected physical weak-action columns with their old
values. It reports cold assembly time and explicit factor-storage size;
setup is separate. These are not total eigenmode solution times. No
acceleration claim is justified until actual CI results and subsequent
end-to-end comparisons with the same seeds, ranks, tolerances and equations.
The older in-progress Rawat calculations are not modified or cancelled.
