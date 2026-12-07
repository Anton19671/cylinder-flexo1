# Priority frequency comparisons: MVI-1 through MVI-8

The corrected KL results on the three square meshes used by Zhong are
already available from run 47860065767. Prioritize the corresponding
independent rank calculations for the other six theories on meshes
13x13, 21x21, 33x33. The existing runner, solver, physical inputs,
resource gates and convergence checks remain unchanged. The priority
schedule duplicates pending cases of the original broad matrix, so
count each theory/grid/method/rank only once; use duplicates solely to
check reproducibility. The report compares frequencies, errors and
actual solver times. No additional MAC or modal-subspace study is
required for the report. Record unsupported resource limits and missing
harmonics explicitly; never substitute another method or rank.
