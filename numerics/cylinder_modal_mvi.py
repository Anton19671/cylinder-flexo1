#!/usr/bin/env python3
"""Fixed-rank spatial variational iterations for shell eigenmodes.

Each mechanical and (optional) electrical coefficient has independent
factors sum_r X[c,r,x]*Y[c,r,s]. At fixed partner, solve the constrained
stationarity equations of the modal functional in that X or Y variation
space, then alternate Y -> X as in the static Krysko/Kirichenko solver.

The stationary modal equations are generalized eigen-equations, solved only
on the current separated-factor test space, NOT on the full FDM space.
Electric coefficients are massless and eliminated via stationarity.
All physical shell operators and the existing STATIC/DYNAMIC MVI are unchanged.
This is a small-grid verification implementation, not a certified benchmark.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, cho_solve, eigh, qr, solve, solve_triangular

from cylinder_boundary_spatial import affine_trace_space, separated_profile_directions
from cylinder_variational_fdm import state_scales
from cylinder_variational_mvi import _initial_profiles, reconstruct_profiles
from cylinder_modal_separated_space import normalize_modal_partner
from cylinder_modal_harmonic_spectrum import (
    _harmonic_phase_basis, _harmonic_variation_directions,
    _phase_quadrature_partner, _pure_harmonic_fraction,
    _solve_modal_mvi_harmonic_spectrum,
)

from cylinder_modal_large_harmonic import (
    MAX_PROJECTED_DIRECTIONS, require_modal_mvi_resources)
MAX_PROJECTED_CACHE_BYTES = 64 * 1024 * 1024


def _free_dof_count(constraints):
    """Count unconstrained nodal coefficients without forming a nodal basis."""
    c = np.asarray(constraints, float)
    if c.ndim != 2 or not np.isfinite(c).all():
        raise ValueError("invalid modal trace matrix")
    if not c.shape[0]:
        return c.shape[1]
    row_scale = np.max(np.abs(c), axis=1, initial=0.)
    c = c[row_scale > 0.] / row_scale[row_scale > 0., None]
    if not c.shape[0]:
        return c.shape[1]
    c /= np.linalg.norm(c, axis=1)[:, None]
    _, r, _ = qr(c.T, mode="economic", pivoting=True, check_finite=False)
    diagonal = np.abs(np.diag(r))
    rank = int(np.count_nonzero(
        diagonal > 1.e-12 * np.max(diagonal, initial=0.)))
    return c.shape[1] - rank


def _mass_orthogonal_null(matrix, *, mass_factor=None):
    """Null directions in the physical projected-mass metric (no SVD).

    Two globally distinct modes of a rotational doublet may have nearly
    dependent traces on one frozen rank-one X/Y test space. A relative
    machine-precision QR test then creates an artificial second constraint
    from roundoff. Work instead in mass-whitened coordinates so that every
    discarded row is certified unable to violate the UNCHANGED physical
    mass-orthogonality acceptance of the final independently solved mode.
    """
    c = np.asarray(matrix, float)
    if c.ndim != 2 or not np.isfinite(c).all():
        raise ValueError("invalid modal orthogonality matrix")
    if not c.shape[0]:
        return np.eye(c.shape[1])
    if mass_factor is not None:
        l = np.asarray(mass_factor, float)
        if l.shape != (c.shape[1], c.shape[1]) or not np.isfinite(l).all():
            raise ValueError("MODAL_MVI_INVALID_MASS_FACTOR")
        # M=L@L.T, q=L^-T u, Cq=(C@L^-T)u.
        whitened = solve_triangular(
            l, c.T, lower=True, check_finite=False).T
        orth, triangular, _ = qr(
            whitened.T, mode="full", pivoting=True, check_finite=False)
        diagonal = np.abs(np.diag(triangular))
        physical_overlap_limit = 2.e-7
        rank = int(np.count_nonzero(diagonal > physical_overlap_limit))
        # QR diagonal is only a rank indicator, not a bound on all rows.
        # Certify the maximum overlap attainable on the proposed nullspace.
        while rank < min(whitened.shape):
            candidate = orth[:, rank:]
            bound = float(np.max(np.linalg.norm(
                whitened @ candidate, axis=1), initial=0.))
            if bound <= physical_overlap_limit:
                break
            rank += 1
        null = solve_triangular(
            l.T, orth[:, rank:], lower=False, check_finite=False)
        if (float(np.max(np.linalg.norm(c @ null, axis=1), initial=0.))
                > physical_overlap_limit * (1. + 1.e-8)):
            raise ValueError("MODAL_MVI_INADMISSIBLE_MASS_NULLSPACE")
        return null
    # Preserve the original QR for the initial unweighted seed nullspace.
    row_scale = np.max(np.abs(c), axis=1, initial=0.)
    c = c[row_scale > 0.] / row_scale[row_scale > 0., None]
    if not c.shape[0]:
        return np.eye(c.shape[1])
    c = c / np.linalg.norm(c, axis=1)[:, None]
    q, r, _ = qr(c.T, mode="full", pivoting=True, check_finite=False)
    diagonal = np.abs(np.diag(r))
    cutoff = 1.e-11 * max(float(np.max(diagonal, initial=0.)), 1.e-30)
    rank = int(np.sum(diagonal > cutoff))
    return q[:, rank:]


def _significant_modal_constraints(constraints, mass_factor):
    """Keep rows which can exceed the mass-overlap tolerance in this space."""
    if not len(constraints):
        return constraints
    max_overlaps = np.linalg.norm(solve_triangular(
        mass_factor, constraints.T, lower=True, check_finite=False), axis=0)
    # Final independently checked orthogonality tolerance is 1e-6. A row
    # bounded below this stricter limit cannot violate it for any unit mode.
    return constraints[max_overlaps > 2.e-7]



def _large_frozen_partner_membership_error(basis, scales, field):
    """Linear-cost membership check for the certified fixed-trace Y/X basis.

    fixed_trace_xy_basis and fixed_trace_harmonic_x_basis produce orthogonal,
    unit-length columns in dimensionless coordinates: their local QR columns
    are orthonormal, and distinct (component, node) groups have disjoint
    support.  Avoid an O(N D**2) global Gram or pivoted QR in every halfstep.
    The membership discrepancy is measured in ORIGINAL physical coordinates,
    preserving the same tolerance when components have different scales.
    """
    basis = np.asarray(basis, dtype=float)
    scales = np.asarray(scales, dtype=float)
    field = np.asarray(field, dtype=float)
    if (basis.ndim != 2 or field.ndim != 1 or scales.shape != field.shape
            or basis.shape[0] != field.size or not basis.shape[1]
            or not np.isfinite(basis).all() or not np.isfinite(scales).all()
            or not np.isfinite(field).all() or np.any(scales <= 0.)):
        raise ValueError("MODAL_MVI_INVALID_LARGE_BASIS_MEMBERSHIP_INPUT")
    normalized = basis / scales[:, None]
    column_norm2 = np.einsum("ij,ij->j", normalized, normalized)
    if (not np.isfinite(column_norm2).all()
            or np.max(np.abs(column_norm2 - 1.)) > 1.e-10):
        raise ValueError("MODAL_MVI_LARGE_BASIS_NOT_ORTHONORMAL")
    original_norm = float(np.linalg.norm(field))
    if original_norm <= 0.:
        raise ValueError("MODAL_MVI_ZERO_LARGE_MEMBERSHIP_FIELD")
    scaled_field = field / scales
    projected = normalized @ (normalized.T @ scaled_field)
    difference = (scaled_field - projected) * scales
    return float(np.linalg.norm(difference) / original_norm)

def _modal_variational_step_precision(old_projected, new_projected,
                                      old_physical, new_physical):
    """Check thin-shell stationarity against independent physical field energy.

    Projected stiffness entries and independently evaluated field energy can
    differ slightly for a very thin CUF shell. A small apparent increase in
    the projected Rayleigh quotient is numerical only when the physical
    quotient does not increase and the increase is bounded by the observed
    matrix-versus-field disagreement. Reject any gross disagreement.
    This check never modifies eigenvalues, eigenvectors, K, M or MVI rank.
    """
    values = np.asarray((old_projected, new_projected,
                         old_physical, new_physical), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("MODAL_MVI_NONFINITE_VARIATIONAL_ENERGY")
    tolerance = 1.e-10 * max(1., abs(old_projected), abs(new_projected))
    physical_tolerance = 1.e-10 * max(1., abs(old_physical), abs(new_physical))
    observed_mismatch = (abs(old_physical-old_projected) +
                         abs(new_physical-new_projected))
    increased = new_projected-old_projected
    if increased > tolerance:
        scale = max(1., *(abs(float(v)) for v in values))
        # A large discrepancy cannot be classified as roundoff even if
        # two independently measured physical values happen to match.
        if (observed_mismatch > 1.e-6 * scale or
                increased > observed_mismatch + tolerance or
                new_physical > old_physical + physical_tolerance):
            raise ValueError(
                "MODAL_MVI_PROJECTED_VARIATIONAL_INCREASE: "
                f"lambda_old={old_projected:.12g}, "
                f"lambda_new={new_projected:.12g}, "
                f"physical_old={old_physical:.12g}, "
                f"physical_new={new_physical:.12g}")
        return True, observed_mismatch
    return False, observed_mismatch


def _modal_ritz_value(kz, mz, candidate):
    """Evaluate a computed modal vector against the ORIGINAL projected K/M.

    The low LAPACK eigenvalue of a very thin CUF shell can lose significant
    absolute precision in a pencil with a huge spectral range. Its Rayleigh
    quotient is a more faithful energy measure than the eigenvalue reported
    by the generalized eigensolver. This evaluates rather than adjusts the
    physical eigenvector, and it does not alter K, M or the MVI subspace.
    """
    candidate = np.asarray(candidate, dtype=float)
    numerator = float(candidate @ kz @ candidate)
    denominator = float(candidate @ mz @ candidate)
    if (not np.isfinite(numerator) or not np.isfinite(denominator)
            or denominator <= 0.):
        raise ValueError("MODAL_MVI_INVALID_RITZ_QUOTIENT")
    return numerator / denominator


def _mass_project_previous_mode(bm, z, mz, previous_field, mass_action, *, mass_factor=None):
    """Mass-orthogonal old trial state in the CURRENT admissible Y/X space.

    The frozen partner space can acquire new, independent constraints when
    a nearly degenerate sixth mode is made orthogonal to earlier modes.
    Euclidean projection of its coefficients is *not* the admissible mass
    projection and must not be used for the variational comparison.

    A tiny but real change of that projection is expected when rotating
    within a repeated eigenspace: it is not a lost frozen-partner direction.
    Fail if the projected state has effectively no mass instead of treating
    a numerical threshold on Euclidean shape difference as a physics rule.
    """
    old = np.asarray(previous_field, float).ravel()
    bm, z = np.asarray(bm, float), np.asarray(z, float)
    if (old.ndim != 1 or bm.ndim != 2 or z.ndim != 2
            or bm.shape[1] != z.shape[0] or old.size != bm.shape[0]
            or not np.isfinite(old).all()):
        raise ValueError("MODAL MVI invalid previous-shape mass projection")
    physical_mass = np.asarray(mass_action(old), float).ravel()
    if physical_mass.shape != old.shape or not np.isfinite(physical_mass).all():
        raise ValueError("MODAL MVI invalid previous modal mass action")
    original_mass = float(old @ physical_mass)
    if not np.isfinite(original_mass) or original_mass <= 0.:
        raise ValueError("MODAL MVI: nonpositive previous modal mass")
    # (B Z)^T M q = Z^T (B^T M q): no full-size B Z temporary.
    rhs = z.T @ (bm.T @ physical_mass)
    # The calling halfstep has already verified/factorized the identical
    # projected mass matrix. Reuse that Cholesky factor, never factorize the
    # same matrix twice; retain the original independent path for callers
    # that do not supply a factor.
    coords = (solve(mz, rhs, assume_a="pos", check_finite=True)
              if mass_factor is None else
              cho_solve((mass_factor, True), rhs, check_finite=True))
    retained_mass = float(coords @ mz @ coords)
    if (not np.isfinite(retained_mass)
            or retained_mass <= 1.e-12 * original_mass):
        raise ValueError("MODAL_MVI_OLD_MODE_LOST_IN_ORTHOGONAL_SPACE")
    # A true mass projection cannot have more energy than the original.
    # A substantial violation means the assembled mass action and its
    # projected matrix are inconsistent (not a candidate for relaxation).
    if retained_mass > original_mass * (1. + 1.e-6):
        raise ValueError("MODAL_MVI_PROJECTED_MASS_INCONSISTENT")
    return coords


def _modal_shape_changes(previous_q, current_q, previous_p, current_p,
                         mass_action):
    """Mass-normalized mechanical and electric shape changes, sign aligned.

    Only mechanical displacements carry physical inertia. Electrical factors
    are quasi-static but must still stop changing before a coupled
    eigenmode is accepted. This checks convergence; it does not change K/M.
    """
    old_q = np.asarray(previous_q, dtype=float).ravel()
    new_q = np.asarray(current_q, dtype=float).ravel()
    if old_q.shape != new_q.shape or not np.isfinite(old_q).all() or not np.isfinite(new_q).all():
        raise ValueError("MODAL_MVI_INVALID_MODE_SHAPES")
    old_mass = float(old_q @ mass_action(old_q))
    new_mass = float(new_q @ mass_action(new_q))
    if not (np.isfinite(old_mass) and np.isfinite(new_mass)
            and old_mass > 0. and new_mass > 0.):
        raise ValueError("MODAL MVI: invalid mass in shape comparison")
    overlap = float(old_q @ mass_action(new_q))
    if not np.isfinite(overlap):
        raise ValueError("MODAL_MVI_INVALID_MODE_OVERLAP")
    orientation = -1 if overlap < 0. else 1
    cosine = np.clip(orientation * overlap / np.sqrt(old_mass * new_mass), 0., 1.)
    mechanical_change = float(np.sqrt(max(0., 2. - 2. * cosine)))
    if (previous_p is None) != (current_p is None):
        raise ValueError("MODAL_MVI_ELECTRIC_SHAPE_MISSING")
    electric_change = 0.
    if current_p is not None:
        old_p = np.asarray(previous_p, dtype=float).ravel()
        new_p = np.asarray(current_p, dtype=float).ravel()
        if (old_p.shape != new_p.shape or not np.isfinite(old_p).all()
                or not np.isfinite(new_p).all()):
            raise ValueError("MODAL_MVI_INVALID_ELECTRIC_SHAPES")
        old_unit = old_p / np.sqrt(old_mass)
        new_unit = orientation * new_p / np.sqrt(new_mass)
        electric_change = float(np.linalg.norm(new_unit - old_unit) /
            max(np.linalg.norm(new_unit), np.linalg.norm(old_unit), 1.e-30))
    return orientation, mechanical_change, electric_change


def _initial_factors(components, rank, nx, ns, mode):
    """Reproducible factors, not precomputed FDM mode shapes."""
    rng = np.random.default_rng(94031 + 101 * mode + 37 * rank)
    x = np.empty((components, rank, nx), float)
    y = np.empty((components, rank, ns), float)
    for c in range(components):
        x[c] = np.linalg.qr(rng.normal(size=(nx, rank)), mode="reduced")[0].T
        y[c] = np.linalg.qr(rng.normal(size=(ns, rank)), mode="reduced")[0].T
    return x, y


from cylinder_modal_linear_physics import _LocalMechanicalTangent, _kl_linear_local_tangent

class _SeparatedModalProblem:
    def __init__(self, prepared, density, rank, *, harmonic_scan=False):
        self.prepared = prepared
        self.f = prepared.problem.functional
        self.q0, self.p0 = prepared.mechanical, prepared.electrical
        self.nm = self.q0.size
        self.ne = 0 if self.p0 is None else self.p0.size
        self.shape = self.q0.shape
        self.n_components = self.shape[0] + (0 if self.p0 is None else self.p0.shape[0])
        self.nx, self.ns = self.shape[1:]
        self.rank = rank
        if not 1 <= rank <= 8 or rank > min(self.nx, self.ns):
            raise ValueError("MODAL MVI rank must be 1..8 and <= min(nx, ns)")
        self.resource_estimate = require_modal_mvi_resources(
            self.nx, self.ns, self.n_components, rank)
        self.large_harmonic = self.nx*self.ns > 256
        if self.large_harmonic and self.ne:
            raise ValueError("MODAL_MVI_LARGE_GRID_REQUIRES_MECHANICAL_ONLY")
        self.axial_trace_bases = None
        if self.large_harmonic:
            from cylinder_modal_large_harmonic import mechanical_fixed_trace_mask
            from cylinder_modal_axial_traces import uniform_axial_mechanical_traces
            try:
                self.fixed_mask=mechanical_fixed_trace_mask(prepared.problem,self.q0)
                c=np.empty((0,self.nm))
                target=np.empty(0)
            except ValueError as exc:
                if str(exc) != "MODAL_LARGE_HARMONIC_UNSUPPORTED_COUPLED_TRACE":
                    raise
                self.axial_trace_bases, self.fixed_mask, c = (
                    uniform_axial_mechanical_traces(prepared.problem,self.q0))
                target=np.zeros(c.shape[0])
        else:
            first=prepared.problem.assemble(self.q0,self.p0)
            if np.max(np.abs(first.space.origin),initial=0.)>1.e-10:
                raise ValueError("MODAL MVI needs homogeneous essential boundary conditions")
            c,target=first.space.matrix,first.space.target
        if np.max(np.abs(target), initial=0.) > 1.e-12:
            raise ValueError("MODAL MVI cannot prescribe nonzero supports")
        has_m = np.any(c[:, :self.nm] != 0., axis=1)
        has_e = np.any(c[:, self.nm:] != 0., axis=1)
        if np.any(has_m & has_e) or np.any(~(has_m | has_e)):
            raise ValueError("MODAL MVI cannot separate mixed mechanical/electric constraints")
        self.cm = c[has_m, :self.nm]
        self.ce = c[has_e, self.nm:]
        if self.large_harmonic and self.axial_trace_bases is not None:
            self.n_mechanical_free_dofs = self.ns * sum(
                basis.shape[1] for basis in self.axial_trace_bases)
        elif self.large_harmonic:
            self.n_mechanical_free_dofs = self.nm - int(self.fixed_mask.sum())
        else:
            self.n_mechanical_free_dofs = _free_dof_count(self.cm)
        self.n_electric_free_dofs = (0 if self.large_harmonic else _free_dof_count(self.ce))
        self.step = prepared.settings.tangent_step_scaled
        self.scales = state_scales(self.f, self.q0, self.p0, prepared.settings)
        self.velocity0 = np.zeros_like(self.q0)
        self.density = density
        self._cuf_mass = None
        if self.f.theory.startswith("CUF_"):
            from cuf_g3d_weak import mass_matrix_te
            self._cuf_mass = mass_matrix_te(
                radius_m=self.f.R, thickness_m=self.f.h,
                rho_kg_m3=density, te_order=int(self.f.theory[-1]))
        # A completed mode never changes. Reuse its physical mass action
        # across all X/Y sweeps and orthogonality projections.
        self._previous_mass_cache = {}
        self._local_tangent = (None if self.ne else
                               _LocalMechanicalTangent(prepared.problem, self.f, self.step))
        # Exact reference-state KL/director inertia is constant across all
        # Y/X sweeps. Cache q, q_x and q_s jets once, retaining all KL and
        # Reddy director terms rather than falling back to a nodal mass.
        self._linear_mass_jet_block = None
        if not self.ne and self.f.theory in ("KL", "FSDT", "REDDY"):
            from cylinder_modal_separated_projector import (
                exact_linear_inertial_jet_matrix)
            local_mass = exact_linear_inertial_jet_matrix(
                self.f, self.density, self._local_tangent)
            nd = self.f.n_derivatives
            active = [c * nd + d for c in range(self.f.n_mechanical)
                      for d in range(3)]
            self._linear_mass_jet_block = local_mass[
                np.ix_(active, active)]

    def previous_mass(self, direction):
        key = id(direction)
        entry = self._previous_mass_cache.get(key)
        if entry is not None and entry[0] is direction:
            return entry[1]
        result = self.mass(direction)
        self._previous_mass_cache[key] = (direction, result)
        return result

    def mass(self, direction):
        q = np.asarray(direction, float).reshape(self.shape)
        if getattr(self, "_cuf_mass", None) is not None:
            n = self._cuf_mass.shape[0]
            transformed = np.einsum(
                "ij,cjkl->cikl", self._cuf_mass,
                q.reshape(3, n, self.nx, self.ns))
            return (transformed.reshape(self.shape) * self.f.W[None, ...]).ravel()
        if getattr(self, "_linear_mass_jet_block", None) is not None:
            from cylinder_functional_assembly import (
                MECHANICAL_DERIVATIVES, _assemble_adjoint)
            spec = MECHANICAL_DERIVATIVES[:3]
            jets = np.stack(self.f._field_derivatives(q, spec), axis=1)
            ncomp = self.f.n_mechanical
            local = (self._linear_mass_jet_block @
                     jets.reshape(ncomp * 3, -1)
                     ).reshape(ncomp, 3, self.nx, self.ns)
            result = np.zeros_like(q)
            for d, (_, dx, ds) in enumerate(spec):
                result += _assemble_adjoint(
                    local[:, d], self.f.W, self.f.dxp[dx], self.f.dsp[ds])
            return result.ravel()
        return self.f.mass_action(q, density_kg_m3=self.density,
                                  mechanical=self.q0, velocity=self.velocity0).ravel()

    def stiffness(self, direction):
        """Tangent action via the unchanged discrete first variation."""
        direction = np.asarray(direction, float)
        if direction.shape != (self.nm + self.ne,):
            raise ValueError("MODAL MVI tangent vector shape")
        if self._local_tangent is not None:
            return self._local_tangent.action(direction.reshape(self.shape))
        def force(sign):
            state = sign * self.step * direction
            q = state[:self.nm].reshape(self.shape)
            p = None if not self.ne else state[self.nm:].reshape(self.p0.shape)
            _, residual, _ = self.prepared.problem.evaluate_effective_residual(q, p)
            return residual
        return (force(1.) - force(-1.)) / (2. * self.step)

    def projected_bases(self, x, y, axis):
        """Constrain only the actual frozen-partner X/Y test directions."""
        ncm = self.shape[0]
        def constrained_basis(constraints, scales, directions):
            # Work in dimensionless field coordinates. Frozen partners have
            # unit norm after QR; an already satisfied trace can leave only
            # roundoff in C*T. A relative rank test against that noise alone
            # invents constraints and removes part of the current shape.
            c = constraints * scales[None, :]
            if self.large_harmonic:
                d=directions.copy()
                d[self.fixed_mask,:]=0.
                norms=np.linalg.norm(d,axis=0)
                keep=norms>max(1.e-13,1.e-12*float(np.max(norms,initial=0.)))
                if not np.any(keep):
                    return np.empty((len(scales),0))
                d=d[:,keep]
                norms=np.linalg.norm(d,axis=0)
                gram=d.T@d
                if np.max(np.abs(gram-np.diag(norms*norms)))<1.e-10*max(1.,np.max(norms*norms)):
                    orth=d/norms[None,:]
                else:
                    orth,rr,_=qr(d,mode="economic",pivoting=True,check_finite=False)
                    diag=np.abs(np.diag(rr))
                    valid=int(np.count_nonzero(diag>1.e-12*np.max(diag,initial=0.)))
                    orth=orth[:,:valid]
                if np.max(np.abs(orth[self.fixed_mask,:]),initial=0.)>1.e-11:
                    raise ValueError("MODAL_LARGE_HARMONIC_TRACE_MISMATCH")
                return scales[:,None]*orth
            space = affine_trace_space(
                c, np.zeros(len(c)), np.zeros(len(scales)),
                directions=directions,
                constraint_rank_floor=1.e-10 * np.max(
                    np.linalg.norm(directions, axis=0), initial=0.))
            if np.max(np.abs(space.matrix @ space.basis), initial=0.) > 1.e-10:
                raise ValueError("MODAL MVI: inadmissible frozen-partner basis")
            return scales[:, None] * space.basis

        if self.large_harmonic and getattr(self, "axial_trace_bases", None) is not None:
            from cylinder_modal_axial_traces import (
                axial_trace_xy_basis, axial_trace_harmonic_x_basis)
            harmonic = getattr(self, "circumferential_harmonic", None)
            if harmonic is not None:
                if axis != "X":
                    raise ValueError("MODAL_MVI_LARGE_INITIAL_HARMONIC_REQUIRES_X")
                bm = axial_trace_harmonic_x_basis(
                    y[:ncm], harmonic, self.axial_trace_bases,
                    self.scales[:self.nm],
                    max_directions=MAX_PROJECTED_DIRECTIONS)
            else:
                bm = axial_trace_xy_basis(
                    x[:ncm], y[:ncm], axis, self.axial_trace_bases,
                    self.scales[:self.nm],
                    max_directions=MAX_PROJECTED_DIRECTIONS)
            if not bm.shape[1]:
                raise ValueError("MODAL MVI: no admissible axial-trace directions")
            return bm, np.empty((0, 0))
        if self.large_harmonic:
            from cylinder_modal_separated_space import (
                fixed_trace_xy_basis, fixed_trace_harmonic_x_basis)
            # A rank>2 harmonic initial X conditioning step temporarily
            # sets circumferential_harmonic. The old large-grid branch
            # ignored it, introduced off-sector X test directions, then
            # failed the exact harmonic factor reconstruction in fit().
            # Intersect the REAL frozen Y span with the requested sector
            # for this initial X step only. All subsequent Y/X sweeps stay
            # unrestricted fixed-rank Kryshko--Kirichenko iterations.
            harmonic = getattr(self, "circumferential_harmonic", None)
            if harmonic is not None:
                if axis != "X":
                    raise ValueError(
                        "MODAL_MVI_LARGE_INITIAL_HARMONIC_REQUIRES_X")
                bm = fixed_trace_harmonic_x_basis(
                    y[:ncm], harmonic, self.fixed_mask,
                    self.scales[:self.nm],
                    max_directions=MAX_PROJECTED_DIRECTIONS)
            else:
                bm = fixed_trace_xy_basis(
                    x[:ncm], y[:ncm], axis, self.fixed_mask,
                    self.scales[:self.nm],
                    max_directions=MAX_PROJECTED_DIRECTIONS)
            if not bm.shape[1]:
                raise ValueError("MODAL MVI: no admissible mechanical directions in " + axis)
            return bm, np.empty((0, 0))
        harmonic = getattr(self, "circumferential_harmonic", None)
        dm = (separated_profile_directions(x[:ncm], y[:ncm], axis)
              if harmonic is None else _harmonic_variation_directions(
                  x[:ncm], y[:ncm], axis, harmonic))
        if self.large_harmonic and self.ns>21 and harmonic is not None and axis=='Y':
            from cylinder_modal_large_harmonic import projected_harmonic_y_basis
            bm=projected_harmonic_y_basis(x[:ncm],self.fixed_mask,self.scales[:self.nm],harmonic)
        else:
            bm = constrained_basis(self.cm, self.scales[:self.nm], dm)
        if not bm.shape[1]:
            raise ValueError("MODAL MVI: no admissible mechanical directions in " + axis)
        if not self.ne:
            return bm, np.empty((0, 0))
        de = (separated_profile_directions(x[ncm:], y[ncm:], axis)
              if harmonic is None else _harmonic_variation_directions(
                  x[ncm:], y[ncm:], axis, harmonic))
        be = constrained_basis(self.ce, self.scales[self.nm:], de)
        return bm, be

    def cached_cuf_projection(self, bm):
        """Reuse K/M only for an identical physical frozen-partner basis.

        Previous-mode constraints are deliberately outside this cache and
        are rebuilt after every projection for each requested eigenform.
        """
        from hashlib import blake2b
        from cylinder_modal_separated_projector import exact_separated_cuf_projection
        # Externally assembled variational pencils can provide exact weak
        # stiffness and mass actions without the full CylinderFunctional.
        # Use the original columnwise assembly, not a CUF shortcut in
        # that situation; physical K/M and acceptance remain unchanged.
        if not hasattr(self, "prepared") or not hasattr(self, "_local_tangent"):
            return None
        if self.ne or bm.shape[1] > 512:
            return exact_separated_cuf_projection(
                self.prepared.problem, self.density, self._local_tangent, bm)
        cache = getattr(self, "_projected_basis_cache", None)
        if cache is None:
            cache = self._projected_basis_cache = {}
        basis = np.ascontiguousarray(bm)
        key = (basis.shape, blake2b(basis.view(np.uint8),
                                   digest_size=16).digest())
        entry = cache.get(key)
        if entry is not None and np.array_equal(entry[0], basis):
            cache.pop(key)
            cache[key] = entry
            return entry[1][0].copy(), entry[1][1].copy()
        projected = exact_separated_cuf_projection(
            self.prepared.problem, self.density, self._local_tangent, bm)
        if projected is not None:
            required = basis.nbytes + sum(matrix.nbytes for matrix in projected)
            if required > MAX_PROJECTED_CACHE_BYTES:
                return projected
            cache.pop(key, None)
            def entry_bytes(item):
                return item[0].nbytes + sum(matrix.nbytes for matrix in item[1])
            used = sum(entry_bytes(item) for item in cache.values())
            while cache and (len(cache) >= 64 or
                             used + required > MAX_PROJECTED_CACHE_BYTES):
                used -= entry_bytes(cache[next(iter(cache))])
                cache.pop(next(iter(cache)))
            cache[key] = (basis.copy(), (projected[0].copy(), projected[1].copy()))
        return projected

    def halfstep(self, x, y, axis, previous, *, current_q=None, on_stage=None,
                 track_mode=False, first_y_harmonic=None, align_harmonic_cluster=False):
        """Stationarity of the modal functional on frozen-partner variations."""
        bm, be = self.projected_bases(x, y, axis)
        # Preserve a valid previous separated direction when numerical
        # constraint-rank decisions have discarded it from the test basis.
        if current_q is not None:
            old_q = np.asarray(current_q, dtype=float).ravel()
            if old_q.shape != (self.nm,) or not np.isfinite(old_q).all():
                raise ValueError("MODAL MVI: invalid previous mechanical field")
            old_norm = float(np.linalg.norm(old_q))
            if old_norm <= 0.:
                raise ValueError("MODAL MVI: zero previous mechanical field")
            trace_error = (float(np.max(np.abs(self.cm @ old_q),initial=0.))
                           if self.axial_trace_bases is not None else
                           float(np.max(np.abs(old_q[self.fixed_mask]),initial=0.))
                           if self.large_harmonic else float(np.linalg.norm(self.cm @ old_q, ord=np.inf)))
            trace_scale = (max(1., old_norm) if self.large_harmonic else
                           max(1., float(np.linalg.norm(self.cm, ord=np.inf)) * old_norm))
            if trace_error > 1.e-9 * trace_scale:
                raise ValueError("MODAL MVI: previous field violates essential traces")
            if self.large_harmonic:
                missing_ratio = _large_frozen_partner_membership_error(
                    bm, self.scales[:self.nm], old_q)
                if not np.isfinite(missing_ratio) or missing_ratio > 1.e-9:
                    raise ValueError(
                        "MODAL_MVI_FROZEN_PARTNER_BASIS_LOST_CURRENT_FIELD: "
                        f"axis={axis} difference={missing_ratio:.6g}")
            else:
                raw = (separated_profile_directions(
                    x[:self.shape[0]], y[:self.shape[0]], axis)
                    if getattr(self, "circumferential_harmonic", None) is None
                    else _harmonic_variation_directions(
                        x[:self.shape[0]], y[:self.shape[0]], axis,
                        self.circumferential_harmonic))
                # QR projection checks membership without the SVD-based lstsq path.
                raw_q, raw_r, _ = qr(raw, mode="economic", pivoting=True,
                                      check_finite=False)
                raw_diag = np.abs(np.diag(raw_r))
                raw_rank = int(np.count_nonzero(
                    raw_diag > 1.e-12 * np.max(raw_diag, initial=0.)))
                raw_error = float(np.linalg.norm(
                    old_q - raw_q[:, :raw_rank] @
                    (raw_q[:, :raw_rank].T @ old_q)) / old_norm)
                if not np.isfinite(raw_error) or raw_error > 1.e-9:
                    raise ValueError(
                        "MODAL MVI: previous field not in frozen-partner span "
                        f"axis={axis} difference={raw_error:.6g}")
                # The admissible test basis must remain inside the current
                # frozen-partner variation space. Appending a missing nodal
                # vector changes the variational method into an enriched FDM
                # subspace, even if that vector satisfies essential traces.
                basis_q, basis_r, _ = qr(bm, mode="economic", pivoting=True,
                                          check_finite=False)
                basis_diag = np.abs(np.diag(basis_r))
                basis_rank = int(np.count_nonzero(
                    basis_diag > 1.e-12 * np.max(basis_diag, initial=0.)))
                missing = old_q - basis_q[:, :basis_rank] @ (
                    basis_q[:, :basis_rank].T @ old_q)
                missing_ratio = float(np.linalg.norm(missing) / old_norm)
                if not np.isfinite(missing_ratio) or missing_ratio > 1.e-9:
                    raise ValueError(
                        "MODAL_MVI_FROZEN_PARTNER_BASIS_LOST_CURRENT_FIELD: "
                        f"axis={axis} difference={missing_ratio:.6g}")
        nm, ne = bm.shape[1], be.shape[1]
        # Report the ACTUAL BC-constrained frozen-partner dimensions.
        # This detects rank-independent trial spaces without forcing
        # physically identical eigenfrequencies to differ.
        if on_stage is not None:
            on_stage("SUBSPACE_DIMENSIONS", nm, ne)
        # When no electric DOFs exist, B is exactly the mechanical basis.
        # Avoid allocating and copying another full physical nodal matrix
        # at every Y/X halfstep. Electric cases retain original block form.
        if ne:
            b = np.zeros((self.nm + self.ne, nm + ne))
            b[:self.nm, :nm] = bm
            b[self.nm:, nm:] = be
        else:
            b = bm
        # Exact CUF tensor contractions compute the SAME projected K/M
        # directly from frozen X/Y factors, without repeated 2D weak actions.
        # Unsupported trial spaces retain the original columnwise assembly.
        projected = self.cached_cuf_projection(bm) if not ne else None
        k = np.empty((nm + ne, nm + ne)) if projected is None else projected[0]
        if on_stage is not None:on_stage("K_BEGIN",0,nm+ne)
        if projected is None:
            for j in range(nm + ne):
                if on_stage is not None:on_stage("K_COLUMN_START",j+1,nm+ne)
                k[:, j] = b.T @ self.stiffness(b[:, j])
                if on_stage is not None:on_stage("K_COLUMN_DONE",j+1,nm+ne)
        elif on_stage is not None:
            on_stage("K_SEPARATED_CONTRACTION",nm+ne,nm+ne)
        if not np.isfinite(k).all():
            raise ValueError("nonfinite MODAL MVI tangent")
        asym = float(np.linalg.norm(k - k.T, ord=np.inf)) / max(
            float(np.linalg.norm(k, ord=np.inf)), 1.e-30)
        if asym > 1.e-5:
            raise ValueError("MODAL MVI tangent is not symmetric")
        k = 0.5 * (k + k.T)
        m = np.empty((nm, nm)) if projected is None else projected[1]
        if on_stage is not None:on_stage("M_BEGIN",0,nm)
        if projected is None:
            for j in range(nm):
                if on_stage is not None:on_stage("M_COLUMN_START",j+1,nm)
                m[:, j] = bm.T @ self.mass(bm[:, j])
                if on_stage is not None:on_stage("M_COLUMN_DONE",j+1,nm)
        elif on_stage is not None:
            on_stage("M_SEPARATED_CONTRACTION",nm,nm)
        if not np.isfinite(m).all():
            raise ValueError("nonfinite MODAL MVI mass matrix")
        if np.linalg.norm(m - m.T, ord=np.inf) > (
                1.e-9 * max(float(np.linalg.norm(m, ord=np.inf)), 1.e-30)):
            raise ValueError("MODAL MVI mass matrix is not symmetric")
        m = 0.5 * (m + m.T)
        mass_factor = cholesky(m, lower=True, check_finite=True)
        keff = k[:nm, :nm].copy()
        electric_recovery = None
        if ne:
            electric_recovery = -solve(k[nm:, nm:], k[nm:, :nm],
                                      assume_a="sym", check_finite=True)
            keff += k[:nm, nm:] @ electric_recovery
            keff = 0.5 * (keff + keff.T)
        constraints = (np.stack([bm.T @ self.previous_mass(q) for q in previous])
                       if previous else np.zeros((0, nm)))
        if len(constraints):
            # A previous mode can already be orthogonal to the entire frozen
            # partner space. A tiny nonzero row then reflects roundoff; forcing
            # its nullspace removes an arbitrary physical direction. Measure
            # the largest possible mass overlap for a unit-mass vector in
            # this space before deciding whether the row can constrain it.
            constraints = _significant_modal_constraints(constraints, mass_factor)
        z = _mass_orthogonal_null(constraints, mass_factor=mass_factor)
        if not z.shape[1]:
            raise ValueError("MODAL MVI rank insufficient for additional orthogonal modes")
        kz, mz = z.T @ keff @ z, z.T @ m @ z
        mz_factor = cholesky(mz, lower=True, check_finite=True)
        # Compare with the *mass-orthogonal* projection of the old shape
        # into the CURRENT constrained frozen-partner test space. This is a
        # physically admissible variational competitor. A small Y/X rotation
        # among nearly repeated modes must not be rejected based on its
        # Euclidean nodal distance to the previous unconstrained shape.
        old_projected_value = None
        reduced = None
        if current_q is not None:
            previous_field = np.asarray(current_q, dtype=float).ravel()
            reduced = _mass_project_previous_mode(
                bm, z, mz, previous_field, self.mass,
                mass_factor=mz_factor)
            old_mass = float(reduced @ mz @ reduced)
            old_projected_value = float(reduced @ kz @ reduced / old_mass)
        if on_stage is not None:on_stage("EIGEN_BEGIN",0,1)
        # A repeated eigenvalue has no unique eigenvector. Tracking only
        # the first LAPACK vector makes the shape jump between sweeps, even
        # if the physical eigenspace is unchanged. Rotate WITHIN the first
        # eigenvalue cluster to maximize mass overlap with the old iterate.
        # Fetch just the lowest cluster, not the full projected spectrum.
        # Extend the window only when its last eigenvalue is still degenerate.
        dimension = kz.shape[0]
        # Doublets dominate uniform cylindrical-shell spectra. Request the
        # first *three* eigenpairs once so the third provides the physical
        # gap certificate for a two-dimensional eigenspace. Previously we
        # requested only two and solved the SAME generalized problem twice
        # whenever the lowest eigenvalue was double. Triples and higher
        # multiplicities still extend the window using the unchanged rule.
        # No K/M/rank, eigenpair selection, or acceptance rule is changed.
        if track_mode:
            # Higher-mode stationary iteration: choose a Ritz eigenspace
            # by its physical mass overlap with the previous iterate.
            # The frozen-partner spaces and K/M are exactly the ordinary
            # unrestricted MVI spaces, not a Fourier-constrained solve.
            if reduced is None and first_y_harmonic is None:
                raise ValueError("MODAL_MVI_TARGET_REQUIRES_PREVIOUS_FIELD")
            eigenvalues, eigvec = eigh(
                kz, mz, driver="gvd", check_finite=True)
            weights = (eigvec.T @ (mz @ reduced) if reduced is not None
                       else np.zeros(len(eigenvalues)))
            groups = []
            j = 0
            while j < len(eigenvalues):
                stop = j + 1
                tol = 1.e-9 * max(1., abs(float(eigenvalues[j])))
                while (stop < len(eigenvalues) and
                       eigenvalues[stop] - eigenvalues[j] <= tol):
                    stop += 1
                groups.append((float(weights[j:stop] @ weights[j:stop]), j, stop))
                j = stop
            if first_y_harmonic is not None:
                # Select a family in the full frozen-partner pencil;
                # never restrict the trial space or perform an auxiliary solve.
                fraction = np.empty(len(eigenvalues))
                for begin in range(0, len(eigenvalues), 32):
                    end = min(begin+32, len(eigenvalues))
                    nodal = bm @ (z @ eigvec[:, begin:end])
                    fields = nodal.reshape(*self.shape, -1)
                    spectrum = np.abs(np.fft.rfft(fields, axis=2))**2
                    energy = np.sum(spectrum, axis=(0, 1))
                    fraction[begin:end] = (energy[int(first_y_harmonic)] /
                        np.maximum(energy.sum(axis=0), 1.e-300))
                valid = [g for g in groups if np.max(fraction[g[1]:g[2]]) >= 1.-1.e-8 and eigenvalues[g[1]] > 0.]
                if not valid:
                    raise ValueError('MODAL_MVI_FIRST_Y_TARGET_NOT_FOUND')
                _, first, stop = min(valid,key=lambda g:g[1])
                selected_index = first + int(np.argmax(fraction[first:stop]))
                # Reference for the original residual refinement: the
                # actual selected Ritz vector, not the initial unit field.
                # Preserve the phase of a repeated Ritz pair when the old
                # iterate already overlaps that eigenspace. Otherwise start
                # from a computed Ritz vector, not an external mode.
                overlap = float(weights[first:stop] @ weights[first:stop])
                if (not align_harmonic_cluster or reduced is None
                        or overlap <= 1.e-12*float(reduced @ mz @ reduced)):
                    reduced = eigvec[:,selected_index].copy()
                    weights = eigvec.T @ (mz @ reduced)
                    overlap = float(weights[first:stop] @ weights[first:stop])
                else:
                    reduced = eigvec[:,first:stop] @ (weights[first:stop]/np.sqrt(overlap))
                    weights = eigvec.T @ (mz @ reduced)
                    overlap = float(weights[first:stop] @ weights[first:stop])
            else:
                overlap, first, stop = max(groups, key=lambda group: group[0])
            old_mass = float(reduced @ mz @ reduced)
            if (not np.isfinite(overlap) or not np.isfinite(old_mass)
                    or old_mass <= 0. or overlap <= 0.5 * old_mass):
                raise ValueError("MODAL_MVI_TARGET_LOST_MASS_OVERLAP")
            selected = eigvec[:, first:stop] @ (
                weights[first:stop] / np.sqrt(overlap))
            value = _modal_ritz_value(kz, mz, selected)
            residual = kz @ selected - value * (mz @ selected)
            relative_residual = np.linalg.norm(residual) / max(
                np.linalg.norm(kz @ selected) +
                abs(value) * np.linalg.norm(mz @ selected), 1.e-30)
            # Refine only a rejected Ritz eigenvector in the original
            # constrained projected pencil. Preserve the tracked cluster and
            # its mass overlap; never relax the residual acceptance threshold.
            if (np.isfinite(relative_residual) and relative_residual > 5.e-9
                    and np.isfinite(value) and value > 0.):
                gaps = []
                if first:
                    gaps.append(float(value - eigenvalues[first-1]))
                if stop < len(eigenvalues):
                    gaps.append(float(eigenvalues[stop] - value))
                # LAPACK eigenvalues of a numerically unresolved doublet can
                # bracket the more accurate Rayleigh quotient in the wrong
                # order. A nonpositive/tiny adjacent gap is not a physical
                # gap certificate. Use the existing Rayleigh acceptance band
                # to exclude such unreliable gaps from the shift selection.
                # The candidate must still satisfy the same overlap, Rayleigh
                # drift and ORIGINAL projected residual checks below.
                if gaps and min(gaps) <= 1.e-8 * max(1., abs(value)):
                    distances = np.abs(eigenvalues - value)
                    reliable = distances[distances > 1.e-8 * max(1., abs(value))]
                    gaps = [float(np.min(reliable))] if reliable.size else []
                if not gaps or min(gaps) > 0.:
                    shift = min([1.e-4 * value] + [0.1*g for g in gaps])
                    trial = selected.copy()
                    original_value = value
                    for _ in range(3):
                        try:
                            v = solve(kz - (original_value-shift)*mz,
                                      mz @ trial, assume_a="sym", check_finite=True)
                        except (ValueError, np.linalg.LinAlgError):
                            break
                        norm2 = float(v @ mz @ v)
                        if not np.isfinite(norm2) or norm2 <= 0.:
                            break
                        trial = v / np.sqrt(norm2)
                        trial_value = _modal_ritz_value(kz, mz, trial)
                        trial_residual = np.linalg.norm(kz @ trial - trial_value*(mz @ trial)) / max(
                            np.linalg.norm(kz @ trial) + abs(trial_value)*np.linalg.norm(mz @ trial), 1.e-30)
                        trial_overlap = float((trial @ mz @ reduced)**2)
                        if (np.isfinite(trial_residual) and trial_residual < relative_residual
                                and trial_overlap > 0.5*old_mass
                                and abs(trial_value-original_value) <= 1.e-8*max(1.,abs(original_value))):
                            selected, value, relative_residual = trial, trial_value, trial_residual
                        if relative_residual <= 5.e-9:
                            break
            if (not np.isfinite(relative_residual) or relative_residual > 5.e-9
                    or not np.isfinite(value) or value <= 0.):
                raise ValueError("MODAL_MVI_TARGET_PROJECTED_EIGENPAIR_FAILED")
            if on_stage is not None:
                on_stage("EIGEN_DONE", stop-first, stop-first)
        else:
            last = min(dimension - 1, 2)
            while True:
                eigenvalues, eigvec = eigh(
                    kz, mz, subset_by_index=(0, last),
                    driver="gvx", check_finite=True)
                value = float(eigenvalues[0])
                cluster_tol = 1.e-9 * max(1., abs(value))
                if last == dimension - 1 or (
                        eigenvalues[-1] - value > cluster_tol):
                    break
                last = min(dimension - 1, max(last + 1, 2 * last + 1))
            multiplicity = int(np.count_nonzero(
                np.abs(eigenvalues - value) <= cluster_tol))
            if on_stage is not None:on_stage("EIGEN_DONE",multiplicity,multiplicity)
            if value < -1.e-8 * max(1., abs(value)):
                raise ValueError("MODAL MVI: negative squared frequency")
            selected = eigvec[:, 0]
            if multiplicity > 1 and reduced is not None:
                # Use the SAME admissible mass projection for tracking a repeated
                # eigenspace: a Euclidean least-squares vector can rotate or mix
                # two otherwise orthogonal circumferential partners.
                family = eigvec[:, :multiplicity]
                weights = family.T @ mz @ reduced
                magnitude = float(np.linalg.norm(weights))
                if np.isfinite(magnitude) and magnitude > 1.e-12:
                    selected = family @ (weights / magnitude)
        # Use the candidate's actual projected Rayleigh quotient. For a
        # thin CUF TE4 shell the LAPACK eigenvalue may differ from the
        # quotient of its own eigenvector (small eigenvalues below a very
        # large stiffness spectrum); only the quotient has the same
        # variational meaning as old_projected_value.
        value = _modal_ritz_value(kz, mz, selected)
        if (not track_mode and old_projected_value is not None and
                value > old_projected_value and
                value - old_projected_value <= 1.e-8 * max(
                    1., abs(value), abs(old_projected_value))):
            selected = reduced / np.sqrt(float(reduced @ mz @ reduced))
            value = old_projected_value
        coeff = z @ selected
        q = bm @ coeff
        p = (None if not self.ne else
             np.zeros(self.ne) if electric_recovery is None else
             be @ (electric_recovery @ coeff))
        return q, p, max(0., value), old_projected_value

    def fit(self, x, y, axis, q, p):
        """Recover exactly the trial field in its fixed-rank separated space.

        For a circular Fourier sector every component is spanned by a single
        constant phase (n=0) or two cos/sin phases (n>0). Generic QR partner
        completion may insert a numerically arbitrary off-sector direction
        for MVI ranks 3..8. Never fit the physical Fourier field against
        that artificial direction: factor the actual sector coefficients.
        """
        field = q if p is None else np.concatenate((q, p))
        scaled = (field / self.scales).reshape(self.n_components, self.nx, self.ns)
        harmonic = getattr(self, "circumferential_harmonic", None)
        if harmonic is not None:
            phase = _harmonic_phase_basis(self.ns, harmonic)
            xnew = np.zeros_like(x)
            ynew = np.zeros_like(y)
            for c in range(self.n_components):
                coefficients = scaled[c] @ phase.T
                # Pivoted QR of the at-most-two phase coordinates, not SVD.
                frame, triangular, _ = qr(
                    coefficients.T, mode="economic", pivoting=True,
                    check_finite=False)
                diagonal = np.abs(np.diag(triangular))
                active = int(np.count_nonzero(
                    diagonal > 1.e-12 * np.max(diagonal, initial=0.)))
                for r in range(min(self.rank, active)):
                    xnew[c, r, :] = coefficients @ frame[:, r]
                    ynew[c, r, :] = frame[:, r] @ phase
            restored = reconstruct_profiles(xnew, ynew)
            if np.linalg.norm(restored-scaled) > 1.e-8 * max(
                    float(np.linalg.norm(scaled)), 1.e-30):
                raise ValueError("MODAL MVI harmonic factor reconstruction failed")
            return xnew, ynew
        if axis == "X":
            x = np.einsum("cxs,crs->crx", scaled, y)
        else:
            y = np.einsum("cxs,crx->crs", scaled, x)
        fit = reconstruct_profiles(x, y)
        if np.linalg.norm(fit - scaled) > 1.e-8 * max(
                float(np.linalg.norm(scaled)), 1.e-30):
            raise ValueError("MODAL MVI separated factor reconstruction failed")
        return x, y

    def represented_state(self, x, y):
        """Return the exact physical field represented by these rank-r factors.

        Fit recovers factors using finite-precision orthogonal projection.
        Carrying the pre-fit nodal field into the next frozen-partner Y/X
        step can falsely reject a perfectly admissible factorized state.
        This does not add nodal directions, change rank or relax tolerances.
        """
        represented = reconstruct_profiles(x, y).ravel() * self.scales
        if (represented.shape != (self.nm + self.ne,)
                or not np.isfinite(represented).all()):
            raise ValueError("MODAL_MVI_INVALID_REPRESENTED_MODAL_STATE")
        q = represented[:self.nm].copy()
        p = None if not self.ne else represented[self.nm:].copy()
        return q, p

    def seed_projected_mass(self, bm):
        """Reference projected mass for an admissible initial X space.

        The original columnwise physical mass action remains the default.
        Experimental assembly can override only this matrix construction.
        The seed, mass-metric QR, random draw and acceptance are unchanged.
        """
        mass_columns = np.column_stack(
            [self.mass(bm[:, j]) for j in range(bm.shape[1])])
        return bm.T @ mass_columns

    def admissible_start(self, mode, previous, *, harmonic_seed=None,
                             harmonic_phase="cos", component_phase="uniform"):
        """Construct a nonzero, homogeneous-BC-admissible fixed-rank seed.

        Random X factors violate clamped-end traces. Starting with a Y
        halfstep on those inadmissible frozen X factors can leave only the
        zero field. Instead, choose the initial X coefficients in the exact
        admissible X variation space with Y frozen, without computing any
        full-grid modal eigenvector or changing the physical stiffness.
        """
        x, y = _initial_factors(self.n_components, self.rank,
                                self.nx, self.ns, mode)
        # Trigonometric INITIAL PARTNERS are seeds, never Fourier constraints:
        # all subsequent frozen-partner X/Y variational directions stay full.
        if harmonic_seed is not None:
            n = int(harmonic_seed)
            if n < 0 or n > self.ns // 2 or harmonic_phase not in ("cos", "sin"):
                raise ValueError("MODAL_MVI_INVALID_PARTNER_SEED")
            angle = 2. * np.pi * np.arange(self.ns) / self.ns
            first = (np.cos(n * angle) if harmonic_phase == "cos"
                     else np.sin(n * angle))
            if float(np.linalg.norm(first)) < 1.e-12:
                raise ValueError("MODAL_MVI_DEGENERATE_PARTNER_SEED")
            first = first / np.linalg.norm(first)
            second = (np.sin(n * angle) if harmonic_phase == "cos"
                      else np.cos(n * angle))
            quadrature_components = (
                _circumferential_seed_components(self.f)
                if component_phase == "circumferential_quadrature" else ())
            if component_phase == "circumferential_quadrature" and (
                    n == 0 or not quadrature_components):
                raise ValueError("MODAL_MVI_INVALID_COMPONENT_PHASE")
            for c in range(self.n_components):
                choices = y[c].T.copy()
                # CUF fields are grouped [u_0..u_N, v_0..v_N, w_0..w_N].
                # Change only the initial angular factors of v coefficients;
                # electrical fields and all later variations remain free.
                selected = (second if c in quadrature_components else first)
                choices[:, 0] = selected / np.linalg.norm(selected)
                if self.rank > 1 and n > 0 and np.linalg.norm(second) > 1.e-12:
                    choices[:, 1] = second / np.linalg.norm(second)
                orth, _ = np.linalg.qr(choices, mode="reduced")
                y[c] = orth.T
        harmonic = getattr(self, "circumferential_harmonic", None)
        if harmonic is not None:
            phases = _harmonic_phase_basis(self.ns, harmonic)
            for c in range(self.n_components):
                for r in range(self.rank):
                    y[c, r] = phases[r % len(phases)]
        x, y = normalize_modal_partner(x, y, "X", getattr(self, "fixed_mask", None))
        bm, be = self.projected_bases(x, y, "X")
        constraints = (np.stack([bm.T @ self.previous_mass(q) for q in previous])
                       if previous else np.zeros((0, bm.shape[1])))
        if len(constraints):
            # Use the same physical mass-overlap gate as the Y/X halfsteps.
            # A preceding mode in another Fourier sector leaves a nonzero
            # roundoff row here. Normalizing that row in the QR nullspace
            # would remove arbitrary axial seed directions.
            projected_mass = self.seed_projected_mass(bm)
            projected_mass = 0.5 * (projected_mass + projected_mass.T)
            mass_factor = cholesky(projected_mass, lower=True,
                                   check_finite=True)
            constraints = _significant_modal_constraints(
                constraints, mass_factor)
        z = _mass_orthogonal_null(
            constraints, mass_factor=mass_factor if len(constraints) else None)
        if not z.shape[1]:
            raise ValueError("MODAL MVI: no admissible independent start for mode")
        rng = np.random.default_rng(54011 + 103*mode + 31*self.rank)
        # Draw in the original frozen-partner coordinates before projecting
        # onto the admissible nullspace. A QR null basis may rotate with the
        # phase of a previous doublet; drawing in its coordinates changes
        # the physical seed even for identical CASEs.
        coeff = z @ rng.standard_normal(z.shape[1])
        q = bm @ coeff
        if (harmonic_seed is not None and self.rank > 2
                and harmonic is None and not self.ne):
            # All configured rank directions are still present in the MVI.
            # For rank >= 3, however, orthonormalizing the two sine/cosine
            # seed partners adds random off-harmonic Y columns. Taking random
            # coefficients in ALL those columns makes a supposedly n-harmonic
            # start non-harmonic; the first Y minimum can then miss a lower
            # angular branch. Project ONLY this initial trial field onto its
            # requested physical Fourier sector. The subsequent X/Y halfsteps
            # still vary every rank factor WITHOUT an angular restriction.
            phase = _harmonic_phase_basis(self.ns, int(harmonic_seed))
            def sector(field):
                values = np.asarray(field, float).reshape(self.shape)
                return ((values @ phase.T) @ phase).ravel()
            trial = sector(q)
            # Previously accepted modes retain their independent physical
            # mass constraints. Orthogonalize within the seed sector rather
            # than fabricating a new or shifted eigenmode.
            for old in previous:
                old_sector = sector(old)
                old_mass = self.mass(old_sector)
                denominator = float(old_sector @ old_mass)
                if denominator > 1.e-20:
                    trial -= old_sector * (float(trial @ old_mass) / denominator)
            sector_mass = float(trial @ self.mass(trial))
            sector_bc = float(np.max(np.abs(self.cm @ trial), initial=0.))
            if (np.isfinite(sector_mass) and sector_mass > 1.e-20
                    and sector_bc <= 1.e-10 * max(1., float(np.linalg.norm(trial)))
                    and all(abs(float(trial @ self.previous_mass(old))) <=
                            1.e-7 * np.sqrt(sector_mass * float(
                                old @ self.previous_mass(old)))
                            for old in previous)):
                q = trial
        norm = np.sqrt(float(q @ self.mass(q)))
        if not np.isfinite(norm) or norm <= 1.e-14:
            raise ValueError("MODAL MVI: degenerate admissible start")
        q = q / norm
        if self.ne:
            # Nonzero electrical seed keeps massless electric Y variations
            # active; it carries no fictitious electrical mass.
            p = (be @ rng.standard_normal(be.shape[1])
                 if be.shape[1] else np.zeros(self.ne))
        else:
            p = None
        x, y = self.fit(x, y, "X", q, p)
        q, p = self.represented_state(x, y)
        return x, y, q, p

    def classical_target_start(self, harmonic, phase, *, parity=None):
        """Simple admissible axial factors; no initial spectral solve.

        Use even Legendre profiles (starting with one) for transverse
        components and odd profiles (starting with 2*x/L-1) for axial
        components. Project onto essential traces and orthogonalize the
        independent rank directions. Only the first separated product is
        active initially; all configured directions enter the first Y solve.
        This seed is for the supported mechanical targeted shell cases.
        """
        x = np.zeros((self.n_components, self.rank, self.nx))
        y = np.zeros((self.n_components, self.rank, self.ns))
        t = np.linspace(-1., 1., self.nx)
        bases = self.axial_trace_bases
        if not self.large_harmonic:
            if not hasattr(self, '_classical_axial_traces'):
                from cylinder_modal_axial_traces import uniform_axial_mechanical_traces
                self._classical_axial_traces = uniform_axial_mechanical_traces(
                    self.prepared.problem, self.q0)[:2]
            bases, fixed = self._classical_axial_traces
            fixed = fixed.reshape(self.shape)
        else:
            fixed = self.fixed_mask.reshape(self.shape)
        if not np.all(fixed == fixed[:, :, :1]):
            raise ValueError("MODAL_MVI_TARGET_NONUNIFORM_TRACES")
        angle = 2. * np.pi * np.arange(self.ns) / self.ns
        first = np.cos(harmonic*angle) if phase == "cos" else np.sin(harmonic*angle)
        second = np.sin(harmonic*angle) if phase == "cos" else np.cos(harmonic*angle)
        quads = _circumferential_seed_components(self.f)
        theory = str(self.f.theory).upper()
        axial = ((0, 3) if theory in ("FSDT", "REDDY") else
                 (0,) if theory == "KL" else tuple(range(self.shape[0]//3)))
        for c in range(self.n_components):
            if parity is None:
                # Preserve the already validated single-target initialization.
                degrees = np.arange(self.rank)*2 + int(c in axial)
                v = np.polynomial.legendre.legvander(t, int(degrees[-1]))[:, degrees]
                v[fixed[c, :, 0], :] = 0.
                if bases is not None:
                    b = bases[c]
                    v = b @ (b.T @ v)
                if np.linalg.matrix_rank(v) != self.rank:
                    raise ValueError("MODAL_MVI_TARGET_UNIT_SEED_RANK")
                x[c] = np.linalg.qr(v, mode="reduced")[0].T
                y[c, 0] = second if c in quads else first
                continue
            degrees = list(range(int(c in axial)^parity, self.nx, 2))
            degrees += list(range(1-(int(c in axial)^parity), self.nx, 2))
            v = np.polynomial.legendre.legvander(t, self.nx-1)[:, degrees]
            v[fixed[c, :, 0], :] = 0.
            if bases is not None:
                b = bases[c]
                v = b @ (b.T @ v)
            columns = []
            for col in v.T:
                w = col.copy()
                for _ in range(2):
                    for prev in columns:
                        w -= prev * float(prev @ w)
                norm = np.linalg.norm(w)
                if norm > 1.e-10 * max(1., np.linalg.norm(col)):
                    columns.append(w/norm)
                if len(columns) == self.rank:
                    break
            if len(columns) != self.rank:
                raise ValueError("MODAL_MVI_TARGET_UNIT_SEED_RANK")
            x[c] = np.stack(columns)
            y[c, 0] = second if c in quads else first
        q, p = self.represented_state(x, y)
        norm = np.sqrt(float(q @ self.mass(q)))
        if not np.isfinite(norm) or norm <= 1.e-14:
            raise ValueError("MODAL_MVI_TARGET_DEGENERATE_UNIT_SEED")
        y /= norm
        q, p = self.represented_state(x, y)
        return x, y, q, p

    def admissible_quadrature_seed(self, previous, electric_previous, earlier):
        """Admissible starting field for the missing rotationally repeated mode.

        ONLY the initial field is rotated. Its factorization retains the
        requested rank; normal unrestricted Y->X MVI then recomputes the
        stationary mode. Never append a transformed field as an eigenmode.
        An earlier member of the same pair or non-harmonic fields are rejected.
        """
        if self.ns % 2 != 1:
            raise ValueError("MODAL_MVI_ROTATED_SEED_NEEDS_ODD_PERIODIC_GRID")
        previous_field = np.asarray(previous, float).reshape(self.shape)
        spectrum = np.abs(np.fft.rfft(previous_field, axis=-1))**2
        energy_by_n = np.sum(spectrum, axis=(0, 1))
        n = int(np.argmax(energy_by_n))
        if n == 0 or _pure_harmonic_fraction(previous_field, n) < 1.-1.e-8:
            raise ValueError("MODAL_MVI_ROTATED_SEED_NOT_SINGLE_HARMONIC")
        q = _phase_quadrature_partner(previous_field, n).ravel()
        norm = np.sqrt(float(q @ self.mass(q)))
        if not np.isfinite(norm) or norm <= 0.:
            raise ValueError("MODAL_MVI_ROTATED_SEED_BAD_MASS")
        q /= norm
        for existing in (*earlier, previous):
            if abs(float(q @ self.previous_mass(existing))) > 1.e-7:
                raise ValueError("MODAL_MVI_ROTATED_SEED_NOT_INDEPENDENT")
        if self.large_harmonic:
            defect = (float(np.max(np.abs(self.cm @ q), initial=0.))
                      if self.axial_trace_bases is not None else
                      float(np.max(np.abs(q[self.fixed_mask]), initial=0.)))
        else:
            defect = float(np.max(np.abs(self.cm @ q), initial=0.))
        if defect > 1.e-10 * max(1., float(np.linalg.norm(q))):
            raise ValueError("MODAL_MVI_ROTATED_SEED_VIOLATES_BC")
        p = (None if electric_previous is None else
             _phase_quadrature_partner(
                 np.asarray(electric_previous).reshape(self.p0.shape), n
             ).ravel() / norm)
        if p is not None and np.max(np.abs(self.ce @ p),initial=0.) > (
                1.e-10 * max(1.,float(np.linalg.norm(p)))):
            raise ValueError("MODAL_MVI_ROTATED_SEED_VIOLATES_ELECTRODES")
        combined = q if p is None else np.concatenate((q,p))
        scaled = (combined / self.scales).reshape(
            self.n_components,self.nx,self.ns)
        x,y = _initial_profiles(
            scaled,self.rank,np.linalg.norm(scaled,axis=(1,2)))
        restored = reconstruct_profiles(x,y)
        if np.linalg.norm(restored-scaled) > 1.e-10 * max(
                1.,float(np.linalg.norm(scaled))):
            raise ValueError("MODAL_MVI_ROTATED_SEED_RANK_RECONSTRUCTION")
        q, p = self.represented_state(x, y)
        return x,y,q,p

    def eigenvalue(self, q, p):
        field = q if p is None else np.concatenate((q, p))
        denominator = float(q @ self.mass(q))
        if denominator <= 0.:
            raise ValueError("MODAL MVI: nonpositive modal mass")
        return float(field @ self.stiffness(field) / denominator)


def _circumferential_seed_components(functional):
    """Angular-quadrature seed fields in the physical theory ordering.

    KL: (u,v,w); FSDT/Reddy: (u,v,w,theta_x,theta_s);
    CUF: (u_0..u_N,v_0..v_N,w_0..w_N).
    This affects initial separated trial factors only, never K/M or BCs.
    """
    theory = str(functional.theory).upper()
    if theory == "KL":
        return (1,)
    if theory in ("FSDT", "REDDY"):
        if int(functional.n_mechanical) != 5:
            raise ValueError("MODAL_MVI_INVALID_DIRECTOR_COMPONENT_ORDER")
        return (1, 4)
    if theory in ("CUF_TE1", "CUF_TE2", "CUF_TE3", "CUF_TE4"):
        n_mechanical = int(functional.n_mechanical)
        n_thickness = n_mechanical // 3
        if n_mechanical != 3 * n_thickness or n_thickness != int(theory[-1]) + 1:
            raise ValueError("MODAL_MVI_INVALID_CUF_COMPONENT_ORDER")
        return tuple(range(n_thickness, 2 * n_thickness))
    return ()


def _modal_seed_plan(operator, mode, requested):
    """Bounded restarts; partners never restrict the variational halfsteps.

    Random starts can miss lower eigenpairs under sequential deflation.
    The trigonometric partners broaden basins but do not select an operator
    harmonic sector; spectral completeness remains unverified.
    """
    count = operator.n_components * operator.nx * operator.ns
    offsets = (0, 31, 101) if count <= 2500 else (0, 31)
    starts = [{"kind": "random", "index": int(mode + offset)}
              for offset in offsets]
    limit = (min(operator.ns // 2, 4) if count <= 2500
             else min(operator.ns // 2, 2) if count <= 8000
             else min(operator.ns // 2, 1))
    for n in range(limit + 1):
        phases = ("cos", "sin") if n > 0 and count <= 2500 else ("cos",)
        for phase in phases:
            starts.append({"kind": "harmonic_partner",
                           "index": int(mode + 503 + 17*n +
                                        (7 if phase == "sin" else 0)),
                           "n": int(n), "phase": phase})
    if operator.rank == 1 and _circumferential_seed_components(operator.f):
        for n in range(1, limit + 1):
            for phase in ("cos", "sin"):
                starts.append({
                    "kind": "harmonic_partner",
                    "index": int(mode + 1103 + 17*n + (7 if phase == "sin" else 0)),
                    "n": int(n), "phase": phase,
                    "component_phase": "circumferential_quadrature"})
    # The C-C 13x13 benchmark has a low n=5 doublet. Rank-two
    # random starts can miss it even when rank one finds it. Keep explicit
    # starts through n=6 on small problems, using the verified probe seeds.
    if count <= 2500:
        # Higher-n angular branches can be among the first twelve modes on
        # thin shells. The former n<=6 cutoff missed the n=7 second axial
        # doublet of the actual Cammalleri CUF TE1 13x21 case (843.00958 Hz).
        # Extend the seed bank only for a requested spectrum of >=10 modes;
        # these are initial partners, never Fourier-restricted MVI equations.
        upper = 6 if requested < 10 else 8
        for n in range(max(5, limit + 1), min(operator.ns // 2, upper) + 1):
            for phase in ("cos", "sin"):
                starts.append({
                    "kind": "harmonic_partner",
                    "index": int(mode + 4001 + 17*n + (7 if phase == "sin" else 0)),
                    "n": n, "phase": phase,
                    # Only the newly added high harmonics in the 12-mode
                    # thin CUF rank-one case need physical u/v quadrature
                    # to initialize the low bending branch. Uniform u/v
                    # phases reach a high membrane basin (~8.3 kHz),
                    # even though the n=7 second axial family is 843 Hz.
                    **({"component_phase": "circumferential_quadrature"}
                       if operator.rank == 1 and n >= 7 and
                       str(operator.f.theory).upper() not in ("FSDT", "REDDY") and
                       _circumferential_seed_components(operator.f)
                       else {})})
                # FSDT/Reddy low bending families have v and theta_s in
                # angular quadrature with u,w,theta_x. The original n=5/6
                # seeds (and n=7/8 uniform seeds) remain untouched. Rank 1
                # needs this *additional* physical partner to reach the same
                # exact separated mode that ranks >=2 can represent using
                # both sine/cosine factors.
                if (operator.rank == 1 and
                        str(operator.f.theory).upper() in ("FSDT", "REDDY")):
                    starts.append({
                        "kind": "harmonic_partner",
                        "index": int(mode + 5101 + 17*n +
                                     (7 if phase == "sin" else 0)),
                        "n": n, "phase": phase,
                        "component_phase": "circumferential_quadrature"})
    # Do not let a larger grid remove the starting partners of any rank
    # needed to explore a requested spectrum of ten or more modes.
    # Preserve the old bank. New partners only initialize the unrestricted
    # X/Y iterations; no FDM eigenvectors or Fourier constraints are used.
    # The finite bank does not constitute a spectrum completeness proof.
    if count > 2500 and requested >= 10:
        quadrature = (operator.rank == 1 and
                      bool(_circumferential_seed_components(operator.f)))
        component_phase = ("circumferential_quadrature" if quadrature
                           else "uniform")
        existing = {(s["n"],s["phase"],s.get("component_phase","uniform"))
                    for s in starts if s["kind"]=="harmonic_partner"}
        for n in range(1, min(operator.ns//2,8)+1):
            for phase in ("cos","sin"):
                key = (n,phase,component_phase)
                if key in existing:
                    continue
                seed = {"kind":"harmonic_partner","n":n,"phase":phase,
                        "index":int(mode+7201+17*n+(7 if phase=="sin" else 0))}
                if quadrature:
                    seed["component_phase"]=component_phase
                starts.append(seed)
    return starts


def solve_modal_mvi(prepared, density, requested, *, progress_callback=None,
                    sweep_callback=None, detail_callback=None, eigen_tolerance=1.e-7,
                    mode_tolerance=1.e-5, harmonic_scan=False,
                    _cached_operator=None, axial_modes_per_harmonic=1,
                    target_harmonic=None):
    """Constrained modal stationarity in alternating Y/X profile spaces.

    Never fall back to FDM, change rank, or accept a stalled mode as
    a completed physical eigenform.
    """
    if prepared.method != "MVI" or prepared.mvi_settings is None:
        raise ValueError("MODAL MVI needs explicit MVI CASE and rank")
    rank = prepared.mvi_settings.rank
    max_sweeps = prepared.mvi_settings.max_sweeps
    if harmonic_scan:
        raise ValueError(
            "MODAL_MVI_HARMONIC_SOLVER_RETIRED: use the unified unrestricted "
            "fixed-rank Y/X modal solver; inspect harmonics after the solve")
    # A reused operator with an earlier rank or CASE silently solves the
    # WRONG variational space while the output claims the requested rank.
    if _cached_operator is not None and (
            getattr(_cached_operator, "rank", None) != rank
            or getattr(_cached_operator, "prepared", None) is not prepared):
        raise ValueError("MODAL_MVI_CACHED_OPERATOR_CASE_OR_RANK_MISMATCH")
    operator = (_cached_operator if _cached_operator is not None else
                _SeparatedModalProblem(prepared, density, rank))
    if target_harmonic is not None:
        if (type(target_harmonic) is not int or requested != 1
                or not 1 <= target_harmonic <= operator.ns // 2
                or operator.ns % 2 != 1 or operator.ne
                or not operator.large_harmonic
                or getattr(operator, "circumferential_harmonic", None) is not None
                or operator.f.geometry_model != "LINEAR"
                or operator.f.material.ell_m != 0.
                or operator.f.material.mu1_c_per_m != 0.
                or operator.f.material.mu2_c_per_m != 0.
                or operator.f.material.kappa_f_per_m != 0.):
            raise ValueError("MODAL_MVI_TARGET_UNSUPPORTED_CASE")
        if (operator.axial_trace_bases is None and not np.all(
                operator.fixed_mask.reshape(operator.shape) ==
                operator.fixed_mask.reshape(operator.shape)[:, :, :1])):
            raise ValueError("MODAL_MVI_TARGET_NONUNIFORM_TRACES")

    def verify_target(q, value, harmonic=target_harmonic):
        # Independent check of the actual physical nodal K/M actions on
        # the complete admissible space. Essential reactions are excluded.
        field = np.asarray(q, float).reshape(operator.shape)
        if _pure_harmonic_fraction(field, harmonic) < 1.-1.e-8:
            raise ValueError("MODAL_MVI_TARGET_WRONG_HARMONIC")
        bases = (operator.axial_trace_bases if operator.large_harmonic else
                 operator._classical_axial_traces[0])
        if bases is not None:
            def project(vector):
                shaped = vector.reshape(operator.shape)
                return np.stack([basis @ (basis.T @ shaped[i])
                    for i, basis in enumerate(bases)]).ravel()
            bc = float(np.max(np.abs(operator.cm @ q), initial=0.))
        else:
            def project(vector):
                out = vector.copy()
                out[operator.fixed_mask] = 0.
                return out
            bc = float(np.max(np.abs(q[operator.fixed_mask]), initial=0.))
        kv, mv = project(operator.stiffness(q)), project(operator.mass(q))
        quality = float(np.linalg.norm(kv-value*mv) /
            max(np.linalg.norm(kv)+abs(value)*np.linalg.norm(mv),1.e-30))
        if (not np.isfinite(quality) or quality > 1.e-6
                or bc > 1.e-10 * max(1., float(np.linalg.norm(q)))):
            raise ValueError("MODAL_MVI_TARGET_FULL_EIGENPAIR_FAILED: "
                             f"n={harmonic}, residual={quality:.6e}, bc={bc:.6e}")
        return quality

    qmodes, pmodes, eigs, cycles = [], [], [], []
    final_xy_spaces = []
    multistart_audit = []

    def solve_candidate(mode, seed):
        last_xy_spaces = {"Y": None, "X": None}
        harmonic_candidate = seed.get("n") if seed["kind"] == "classical_harmonic" else None
        if target_harmonic is not None:
            x, y, initial_q, initial_p = operator.classical_target_start(
                target_harmonic, seed.get("phase", "cos"))
        elif harmonic_candidate is not None:
            x, y, initial_q, initial_p = operator.classical_target_start(
                harmonic_candidate, seed.get("phase", "cos"), parity=seed["parity"])
        elif seed["kind"] == "quadrature_previous":
            x, y, initial_q, initial_p = (
                operator.admissible_quadrature_seed(
                    qmodes[-1], pmodes[-1], qmodes[:-1]))
        else:
            x, y, initial_q, initial_p = operator.admissible_start(
                seed["index"], qmodes, harmonic_seed=seed.get("n"),
                harmonic_phase=seed.get("phase", "cos"),
                component_phase=seed.get("component_phase", "uniform"))
        def harmonic_state(q):
            field = np.asarray(q, float).reshape(operator.shape)
            spectrum = np.abs(np.fft.rfft(field, axis=-1)) ** 2
            energy = np.sum(spectrum, axis=(0, 1))
            total = float(np.sum(energy))
            n = int(np.argmax(energy)) if total > 0. else 0
            fraction = float(energy[n] / total) if total > 0. else 0.
            return n, fraction

        def report_candidate_state(stage, q, p, *, sweep=0, axis=None,
                                   physical_lambda=None):
            if detail_callback is None:
                return
            n, fraction = harmonic_state(q)
            overlaps = [abs(float(q @ operator.previous_mass(old)))
                        for old in qmodes]
            detail_callback(
                stage=stage, mode=mode+1, n_modes=requested, rank=rank,
                attempt=attempt, seed=seed, sweep=sweep, axis=axis,
                # Same unmodified physical Rayleigh quotient already used
                # for the variational acceptance of THIS exact field.
                frequency_hz=float(np.sqrt(max(
                    0., operator.eigenvalue(q, p)
                    if physical_lambda is None else physical_lambda)) /
                                   (2. * np.pi)),
                circumferential_harmonic=n,
                circumferential_harmonic_energy_fraction=fraction,
                max_previous_mass_overlap=(max(overlaps) if overlaps else 0.))

        # The first variational eigenproblem is Y; no conditioning X
        # eigenproblem is performed before the classical Y/X sweeps.
        # Compute the physical energy once per unchanged physical field.
        # All following stationary checks still use independent physical
        # Rayleigh evaluations of each NEW Y/X field.
        physical_value = operator.eigenvalue(initial_q, initial_p)
        report_candidate_state("MVI_CANDIDATE_INITIAL_STATE",
                               initial_q, initial_p,
                               physical_lambda=physical_value)
        last_q = initial_q.copy()
        last_p = None if initial_p is None else initial_p.copy()
        last_lambda = physical_value
        half_q, half_p = initial_q, initial_p
        converged = False
        for sweep in range(1, max_sweeps + 1):
            if detail_callback is not None:
                detail_callback(stage="MVI_SWEEP_START",mode=mode+1,
                    n_modes=requested,rank=rank,sweep=sweep,max_sweeps=max_sweeps)
            # Once the admissible X seed is prepared, preserve the classical
            # static-shell ordering Y -> X for each completed MVI sweep.
            for axis in ("Y", "X"):
                if detail_callback is not None:
                    detail_callback(stage="MVI_HALFSTEP_START",mode=mode+1,
                        n_modes=requested,rank=rank,sweep=sweep,
                        max_sweeps=max_sweeps,axis=axis)
                x, y = normalize_modal_partner(x, y, axis, getattr(operator, "fixed_mask", None))
                def trace(stage, column, total):
                    if stage == "SUBSPACE_DIMENSIONS":
                        actual = {
                            "mechanical_directions": int(column),
                            "electric_directions": int(total)}
                        last_xy_spaces[axis] = actual
                        if detail_callback is not None:
                            detail_callback(stage="MVI_FROZEN_PARTNER_SPACE",
                                mode=mode+1,n_modes=requested,rank=rank,
                                sweep=sweep,max_sweeps=max_sweeps,axis=axis,
                                **actual)
                        return
                    if detail_callback is not None:
                        detail_callback(stage=stage,mode=mode+1,n_modes=requested,
                            rank=rank,sweep=sweep,max_sweeps=max_sweeps,
                            axis=axis,column=column,total_columns=total)
                # half_q/half_p is precisely the last evaluated field:
                # no mutation occurs between the Y and X halfsteps.
                old_value = physical_value
                first_classical_y = harmonic_candidate is not None and sweep == 1 and axis == "Y"
                selected_harmonic = target_harmonic if target_harmonic is not None else harmonic_candidate
                q, p, projected_value, old_projected = operator.halfstep(
                    x, y, axis, qmodes, current_q=None if first_classical_y else half_q, on_stage=trace,
                    **({"track_mode": True,
                        "first_y_harmonic": (selected_harmonic if harmonic_candidate is not None or
                                              (sweep==1 and axis=="Y") else None),
                        **({"align_harmonic_cluster": True} if harmonic_candidate is not None else {})}
                       if selected_harmonic is not None else {}))
                value_half = operator.eigenvalue(q, p)
                # The projected minimum cannot exceed the old shape's
                # Rayleigh quotient on the SAME frozen-partner K and M.
                # Compare those values, not two separately finite-differenced
                # full-field evaluations of the nonlinear shell residual.
                if old_projected is None and not first_classical_y:
                    raise ValueError("MODAL MVI: missing projected old state")
                if first_classical_y:
                    numerical_stationarity = False
                    observed_mismatch = abs(value_half-projected_value)
                    if (not np.isfinite(observed_mismatch) or
                            observed_mismatch > 1.e-6*max(1.,abs(value_half))):
                        raise ValueError("MODAL_MVI_TARGET_ENERGY_MISMATCH")
                elif selected_harmonic is None:
                    numerical_stationarity, observed_mismatch = (
                        _modal_variational_step_precision(
                            old_projected, projected_value, old_value, value_half))
                else:
                    # An excited eigenmode is stationary, not a minimum
                    # over all unconstrained nodal fields. Check energy
                    # consistency rather than imposing ground-state descent.
                    observed_mismatch = (abs(old_value-old_projected) +
                                         abs(value_half-projected_value))
                    if (not np.isfinite(observed_mismatch) or
                            observed_mismatch > 1.e-6 * max(
                                1., abs(old_value), abs(value_half))):
                        raise ValueError("MODAL_MVI_TARGET_ENERGY_MISMATCH")
                    numerical_stationarity = False
                if numerical_stationarity and detail_callback is not None:
                    detail_callback(stage="MVI_NUMERICAL_STATIONARITY",
                        mode=mode+1,sweep=sweep,axis=axis,
                        projected_increase=float(projected_value-old_projected),
                        energy_disagreement=float(observed_mismatch),
                        physical_change=float(value_half-old_value))
                # Separate linearization reproducibility from actual failure
                # of the frozen-partner variational update. This diagnostic
                # makes any mismatch visible; it does not fabricate a mode.
                if detail_callback is not None:
                    detail_callback(stage="MVI_VARIATIONAL_CHECK",mode=mode+1,
                        n_modes=requested,rank=rank,sweep=sweep,axis=axis,
                        projected_lambda_old=None if old_projected is None else float(old_projected),
                        projected_lambda_new=float(projected_value),
                        field_lambda_old=float(old_value),
                        field_lambda_new=float(value_half),
                        tangent_difference_old=None if old_projected is None else float(old_value-old_projected),
                        tangent_difference_new=float(value_half-projected_value))
                x, y = operator.fit(x, y, axis, q, p)
                q, p = operator.represented_state(x, y)
                half_q, half_p = q, p
                physical_value = operator.eigenvalue(q, p)
                report_candidate_state("MVI_HALFSTEP_HARMONIC_AUDIT", q, p,
                                       sweep=sweep, axis=axis,
                                       physical_lambda=physical_value)
                if detail_callback is not None:
                    detail_callback(stage="MVI_HALFSTEP_DONE",mode=mode+1,
                        n_modes=requested,rank=rank,sweep=sweep,axis=axis,
                        frequency_hz=float(np.sqrt(max(0.,value_half))/(2*np.pi)))
            value = physical_value
            if not np.isfinite(value) or value < 0.:
                raise ValueError("MODAL MVI: invalid Rayleigh quotient")
            relative, change, electric_change = (
                float("inf"), float("inf"), float("inf"))
            if last_q is not None:
                orientation, change, electric_change = _modal_shape_changes(
                    last_q, q, last_p, p, operator.mass)
                if orientation < 0:
                    q = -q
                    p = None if p is None else -p
                    x = -x
                    # The next Y halfstep must receive the SAME signed field
                    # as represented by the updated separated profiles.
                    half_q, half_p = q, p
                relative = abs(value - last_lambda) / max(
                    1., abs(value), abs(last_lambda))
            if sweep_callback is not None:
                sweep_callback(mode + 1, requested, sweep, max_sweeps, value)
            if detail_callback is not None:
                detail_callback(stage="MVI_SWEEP_DONE",mode=mode+1,
                    n_modes=requested,rank=rank,sweep=sweep,max_sweeps=max_sweeps,
                    frequency_hz=float(np.sqrt(value)/(2.0*np.pi)),
                    omega_rad_s=float(np.sqrt(value)),
                    modal_amplitude_max=float(np.max(abs(q),initial=0.)),
                    frequency_squared_change_relative=(None if last_lambda is None else relative),
                    shape_change_relative=(None if last_q is None else float(change)),
                    electric_shape_change_relative=(
                        None if p is None else float(electric_change)))
            if (relative <= eigen_tolerance and change <= mode_tolerance
                    and electric_change <= mode_tolerance):
                ready = True
                if selected_harmonic is not None:
                    try:
                        verify_target(q, value, selected_harmonic)
                    except ValueError as exc:
                        if not str(exc).startswith('MODAL_MVI_TARGET_FULL_EIGENPAIR_FAILED'):
                            raise
                        ready = False
                        if detail_callback is not None:
                            detail_callback(stage='MVI_FULL_RESIDUAL_CONTINUE', sweep=sweep, reason=str(exc))
                if ready:
                    converged = True
                    break
            last_lambda, last_q = value, q.copy()
            last_p = None if p is None else p.copy()
        if not converged:
            raise ValueError(
                f"MODAL_MVI_MODE_NOT_CONVERGED: rank={rank}, mode={mode + 1}, "
                f"max_sweeps={max_sweeps}; adjust grid/rank or increase "
                "reference_mvi.max_sweeps. No FDM fallback.")
        modal_mass = np.sqrt(float(q @ operator.mass(q)))
        q = q / modal_mass
        if p is not None:
            p = p / modal_mass
        for previous in qmodes:
            overlap = abs(float(q @ operator.previous_mass(previous)))
            if overlap > 1.e-6:
                raise ValueError(
                    f"MODAL_MVI_MODE_NOT_ORTHOGONAL: mode={mode+1}, "
                    f"overlap={overlap:.5e}")
        if selected_harmonic is not None:
            verify_target(q, value, selected_harmonic)
        return (q.copy(), None if p is None else p.copy(),
                float(value), int(sweep), last_xy_spaces)

    for mode in range(requested):
        if target_harmonic is None:
            plan = _modal_seed_plan(operator, mode, requested)
            if (str(operator.f.theory).upper() in ("KL", "FSDT", "REDDY",
                    "CUF_TE1", "CUF_TE2", "CUF_TE3", "CUF_TE4")
                    and not operator.ne and operator.ns % 2 == 1
                    and getattr(operator, "circumferential_harmonic", None) is None
                    and getattr(operator.f, "geometry_model", None) == "LINEAR"
                    and operator.f.material.ell_m == 0.
                    and operator.f.material.mu1_c_per_m == 0.
                    and operator.f.material.mu2_c_per_m == 0.
                    and operator.f.material.kappa_f_per_m == 0.):
                harmonics = sorted({seed["n"] for seed in plan if "n" in seed})
                plan.extend({"kind":"classical_harmonic", "n":n, "phase":"cos", "parity":parity,
                             "index":9000+2*n+parity}
                            for n in harmonics for parity in (0,1))
        else:
            # Independent physical trial partners only, never an FDM field.
            # Select the target from the unrestricted first Y Ritz space;
            # subsequent Y/X steps use mass-overlap tracking.
            plan = [{"kind": "harmonic_partner", "n": target_harmonic,
                     "phase": phase, "index": 8101+17*target_harmonic+7*i,
                     "component_phase": "circumferential_quadrature"}
                    for i, phase in enumerate(("cos", "sin"))]
        # Missing members of an angularly degenerate pair are difficult to
        # reach with random factors. A quarter-phase rotation of the last
        # converged mode is an independent TRIAL SEED, not a new solver or
        # an assumed eigenpair. It must pass all ordinary Y/X validations.
        if qmodes:
            plan.insert(0, {"kind": "quadrature_previous", "index": int(mode)})
        accepted = []
        failures = []
        for attempt, seed in enumerate(plan, 1):
            if detail_callback is not None:
                detail_callback(stage="MVI_CANDIDATE_START",
                    mode=mode+1,n_modes=requested,rank=rank,
                    attempt=attempt,attempts=len(plan),seed=seed)
            try:
                candidate = solve_candidate(mode, seed)
            except (ValueError, np.linalg.LinAlgError) as exc:
                failures.append({"attempt":attempt,"seed":seed,
                                 "reason":str(exc)[:240]})
                if detail_callback is not None:
                    detail_callback(stage="MVI_CANDIDATE_REJECTED",
                        mode=mode+1,n_modes=requested,rank=rank,
                        attempt=attempt,reason=str(exc)[:240])
                continue
            accepted.append((*candidate, seed, attempt))
            if detail_callback is not None:
                detail_callback(stage="MVI_CANDIDATE_CONVERGED",
                    mode=mode+1,n_modes=requested,rank=rank,
                    attempt=attempt,seed=seed,
                    frequency_hz=float(np.sqrt(candidate[2])/(2.*np.pi)))
        if not accepted:
            raise ValueError(
                f"MODAL_MVI_NO_CONVERGED_CANDIDATE: rank={rank}, "
                f"mode={mode+1}, seeds={len(plan)}, "
                f"last_failure={failures[-1] if failures else 'none'}")
        # Candidates passed the same physical BC, mass normalization and
        # previous-mode orthogonality checks. Choose the lowest actual
        # Rayleigh eigenvalue rather than the first local stationary point.
        q,p,value,sweep,last_xy_spaces,winning_seed,winning_attempt = min(
            accepted,key=lambda candidate:(candidate[2],candidate[6]))
        multistart_audit.append({
            "tried":len(plan),"converged":len(accepted),
            "selected_seed":winning_seed,"selected_attempt":winning_attempt,
            "frequencies_hz":sorted(float(np.sqrt(c[2])/(2.*np.pi))
                                    for c in accepted),
            "failed_attempts":failures})
        if detail_callback is not None:
            detail_callback(stage="MVI_CANDIDATE_SELECTED",
                mode=mode+1,n_modes=requested,rank=rank,
                attempt=winning_attempt,seed=winning_seed,
                converged=len(accepted),attempts=len(plan),
                frequency_hz=float(np.sqrt(value)/(2.*np.pi)))
        qmodes.append(q.copy())
        pmodes.append(None if p is None else p.copy())
        eigs.append(value)
        cycles.append(sweep)
        final_xy_spaces.append({
            axis: (None if last_xy_spaces[axis] is None
                   else dict(last_xy_spaces[axis]))
            for axis in ("Y", "X")})
        if detail_callback is not None:
            detail_callback(stage="MVI_MODE_DONE",mode=mode+1,
                n_modes=requested,rank=rank,sweep=sweep,
                frequency_hz=float(np.sqrt(value)/(2.0*np.pi)),
                omega_rad_s=float(np.sqrt(value)),
                modal_amplitude_max=float(np.max(abs(q),initial=0.)))
        if progress_callback is not None:
            progress_callback(mode + 1, requested)
    order = np.argsort(eigs)
    eigenvalues = np.asarray(eigs)[order]
    q_out = np.stack([qmodes[i].reshape(operator.shape) for i in order])
    p_out = (None if not operator.ne else np.stack(
        [pmodes[i].reshape(operator.p0.shape) for i in order]))
    omega = np.sqrt(np.maximum(eigenvalues, 0.))
    # A configured rank applies independently to every CUF component.
    # Report the rank of the assembled vector field as well, so MVI-1
    # cannot be misrepresented as globally rank-one in FDM comparisons.
    global_mode_ranks = []
    for field in q_out:
        assembled = field.reshape(field.shape[0] * field.shape[1],
                                  field.shape[2])
        _, triangular, _ = qr(assembled.T, mode="economic",
                              pivoting=True, check_finite=False)
        diagonal = np.abs(np.diag(triangular))
        cutoff = 1.e-10 * np.max(diagonal, initial=0.)
        global_mode_ranks.append(int(np.count_nonzero(diagonal > cutoff)))
    return {
        "theory": operator.f.theory,
        "method": "MVI", "rank": rank, "rank_scope": "per_component",
        "global_mode_ranks": global_mode_ranks,
        "density_kg_m3": density,
        "frequencies_hz": omega / (2. * np.pi),
        "omega_rad_s": omega, "omega_squared_rad2_s2": eigenvalues,
        "mechanical_modes": q_out, "electrical_modes": p_out,
        "n_mechanical_free_dofs": operator.n_mechanical_free_dofs,
        "n_electric_free_dofs": operator.n_electric_free_dofs,
        "mvi_sweeps": [cycles[i] for i in order],
        "mvi_final_xy_trial_dimensions": [final_xy_spaces[i] for i in order],
        "mvi_multistart_audit": [multistart_audit[i] for i in order],
        "mvi_seed_strategy": (
            "bounded_random_plus_classical_harmonic_YX_starts" if target_harmonic is None
            else "classical_simple_profiles_Y_first_then_mass_overlap_tracking"),
        **({} if target_harmonic is None else {
            "mvi_target_harmonic": target_harmonic,
            "mvi_target_full_eigenpair_residual": verify_target(qmodes[0], eigs[0]),
            "mvi_target_lowest_family_verified": False}),
        "mode_discovery_indices": [int(i + 1) for i in order],
        # Sequential deflation certifies neither globally lowest ordering
        # nor completeness of the full discrete spectrum.
        "global_spectrum_completeness_verified": False,
        "modal_spectrum_selection": (
            "fourier_restricted_sequential_stationary_candidates"
            if getattr(operator, "circumferential_harmonic", None) is not None
            else ("unrestricted_fixed_rank_sequential_stationary_candidates"
                  if target_harmonic is None else
                  "unrestricted_fixed_rank_targeted_stationary_candidate")),
        "mvi_modal_algorithm": (
            "fixed_rank_fourier_restricted_variational_YX_stationarity"
            if getattr(operator, "circumferential_harmonic", None) is not None
            else "fixed_rank_constrained_variational_YX_stationarity"),
        "classical_unrestricted_mvi": (
            getattr(operator, "circumferential_harmonic", None) is None),
        "harmonic_sector_restriction": (
            getattr(operator, "circumferential_harmonic", None) is not None),
    }


__all__ = ("MAX_PROJECTED_DIRECTIONS", "solve_modal_mvi")


