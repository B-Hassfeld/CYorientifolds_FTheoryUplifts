# =============================================================================
# This file is part of CYTools.
#
# CYTools is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# CYTools is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE.  See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# CYTools. If not, see <https://www.gnu.org/licenses/>.
# =============================================================================
#
# -----------------------------------------------------------------------------
# Description:  Calabi-Yau complete intersections of arbitrary codimension in
#               simplicial toric varieties.
#
#               Example (the quintic threefold in P^4):
#                   from CYorientifolds_FTheoryUplifts.CICY import CICY
#                   rays=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[-1,-1,-1,-1]]
#                   Y=CICY(rays,[[5,0,0,0,0]])    # shifted to [1,1,1,1,1]
#                   Y.hodge_numbers_stringy()     # no fan needed
#                   Y.hodge_numbers()             # builds the fan
#                   Y.toric_chern_class(2,in_glsm_basis=True)
#                   Y.mori_cone()                 # in the GLSM basis of Y.glsm()
#                   Y.compute_gv(max_deg=3)
# -----------------------------------------------------------------------------
from __future__ import annotations

from collections.abc import Sequence
from functools import reduce
from itertools import combinations, permutations, product
from typing import Literal
import warnings

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import qr
from flint import fmpz_mat

import cygv
from cytools import Polytope, h_polytope, Cone
from cytools.cone import dualize
from cytools.vector_config import VectorConfiguration
from cytools.vector_config.fan import Fan

from . import CICY_orientifold_functions as COF

__all__ = ["CICY"]


class CICY:
    """
    **Description:**
    A Calabi-Yau complete intersection Y = D^(1) ∩ ... ∩ D^(r) of generic sections of r toric divisors in the
    simplicial toric variety X of a fan, of any codimension r. This is the general case of which the anticanonical
    hypersurface (CYTools' `CalabiYau`, r = 1) and the uplift fourfolds of `FT_CY.F_Theory_Uplift` (r = 2) are special
    cases. As for `FT_CY.CY_orientifold` the toric data can be given as a fan, a polytope, a vector configuration or
    the rays themselves; a fan is only constructed when a method needs one (`fan`). All toric data are expressed in
    the prime toric divisors D_1, ..., D_N of the rays, labelled 1, ..., N in the given order; tensors can also be
    expressed in a GLSM basis (see `glsm`, `set_glsm` and the `in_glsm_basis` arguments).
    The divisors are shifted by principal divisors on initialization: first (`COF.sums_to_anticanonical`) so that they
    sum to the anticanonical divisor (1, ..., 1), and then, if possible, so that all coefficients are 0 or 1, i.e. the
    divisors form a partition of the rays (`is_partition`).
    **Arguments:**
    - `fan_polytope_or_points (Polytope | VectorConfiguration | Fan | np.ndarray | list[list[int]])`: The toric data:
      a `Polytope` (its lattice points except the origin are the rays), a `VectorConfiguration`, a `Fan` (whose ray
      labels must be 1, ..., N, all used, e.g. `VectorConfiguration(rays).triangulate()`), or the rays themselves, one
      per row.
    - `divisors (Sequence[ArrayLike])`: The integer coefficient vectors of D^(1), ..., D^(r) in the prime toric
      divisors, one per divisor, ordered as the rays.
    **Raises:**
    - `TypeError`: Raised if the toric data have an unsupported type.
    - `ValueError`: Raised if the rays do not span the lattice, a fan is not simplicial or has other labels, the
      divisors are not integral vectors of the right shape, their number is not between 1 and dim X - 1, or they do
      not sum to the anticanonical class up to linear equivalence.
    """
    def __init__(self, fan_polytope_or_points: Polytope | VectorConfiguration | Fan | np.ndarray | list[list[int]], divisors: Sequence[ArrayLike]|None=None,keep_all=False) -> None:
        self.__fan = None
        self.__polytope=None
        match fan_polytope_or_points:
            case Polytope():
                pts = np.asarray(fan_polytope_or_points.points(), dtype=int)
                pts = pts[pts.any(axis=1)]
                self.__polytope=fan_polytope_or_points
            case VectorConfiguration():
                pts = np.asarray(fan_polytope_or_points.vectors(), dtype=int)
            case Fan():
                pts = np.asarray(fan_polytope_or_points.vectors(), dtype=int)
            case np.ndarray() | list():
                pts = np.asarray(fan_polytope_or_points)
                if pts.ndim != 2 or not np.array_equal(pts, np.rint(pts)):
                    raise ValueError("The rays must be an integer array with one ray per row.")
                pts = np.rint(pts).astype(int)
            case object():
                raise TypeError("Unsupported input type.")
        N, n = pts.shape
        if np.linalg.matrix_rank(pts) != n:
            raise ValueError("The rays must span the lattice.")
        if divisors is None:
            divisors=[np.ones(pts.shape[0],dtype=int)]
        D = np.asarray(divisors)
        if D.ndim != 2 or D.shape[1] != N:
            raise ValueError(f"`divisors` must be a list of coefficient vectors of length {N}, got shape {D.shape}.")
        if not np.array_equal(D, np.rint(D)):
            raise ValueError("The divisor coefficients must be integers.")
        D = np.rint(D).astype(int)
        if not 1 <= len(D) < n:
            raise ValueError(f"The number of divisors must be between 1 and {n - 1}, got {len(D)}.")
        self.__V = pts
        # the Newton polytopes of the given divisors on all given rays, if they are constructed below, and whether they are those of the final rays and divisors
        polytopes_given = None
        polytopes_kept = False
        if isinstance(fan_polytope_or_points, Fan):
            self.__fan = self._checked_fan(fan_polytope_or_points)
        else:
            if not keep_all:
                if pts.any(axis=1).all():
                    # constructed once: COF.intersecting_points uses them here, and `newton_polytopes` afterwards if the reduction of the rays does not change them
                    polytopes_given=[COF.Newton_Polytope(pts,d) for d in D]
                    D_given=D
                pts_for_fan=COF.intersecting_points(pts,D,polytopes=polytopes_given)
                if self.polytope().is_reflexive():
                    vert_diff=COF.row_difference(self.polytope().vertices(),pts_for_fan)
                    if len(vert_diff)>0:
                        pts_for_fan=np.vstack([pts_for_fan,vert_diff])
                # the position in pts of every row of pts_for_fan, in the order of pts_for_fan (COF.get_indices would sort them by pts)
                inds=np.array([COF.get_index(pts,v)[0] for v in pts_for_fan])
                D=[div[inds] for div in D]
                self.__V=pts_for_fan
                if polytopes_given is not None:
                    # the kept rays define the same polytopes as all rays if no ray was dropped (the same inequalities), or for the divisor (1, ..., 1) if they contain the vertices of the polytope of the rays, whose inequalities imply those of all other rays
                    polytopes_kept=len(pts_for_fan)==len(pts) or (bool((D_given==1).all()) and len(COF.row_difference(np.asarray(self.polytope().vertices(),dtype=int),pts_for_fan))==0)
        N, n = self.__V.shape
        # self.__V=pts_for_fan
        self.__N, self.__n, self.__r = N, n, len(D)
        # shift the divisors to sum to the anticanonical divisor, then to a partition if possible
        sums, m = COF.sums_to_anticanonical(self.__V, D)
        if not sums:
            raise ValueError("The divisors do not sum to the anticanonical class up to linear equivalence.")
        D[-1] += self.__V @ m
        D = np.asarray(D, dtype=int)
        if np.isin(D, (0, 1)).all():
            # the divisors now sum to (1, ..., 1), so with coefficients 0 and 1 they already form a partition:
            # they are kept and no search (and no choice of independent rays) is needed
            partition = D
        else:
            partition = _partition_representatives(self.__V, D, self._independent_rows())
        self.__is_partition = partition is not None
        self.__divisors = partition if self.__is_partition else D
        self.__basis = None
        self.__glsm = None
        self.__glsm_default = None
        # the polytopes constructed above are reused if, in addition, the divisors were not changed by the shift to the anticanonical divisor or to a partition
        self.__newton_polytopes = polytopes_given if polytopes_kept and np.array_equal(self.__divisors, D_given[:, inds]) else None
        self.__newton_polytopes_sum = None
        self.__newton_polytopes_conv = None
        self.__is_nef_decomposition = None
        self.__intersection_numbers = None
        self.__intersection_numbers_in_glsm_basis = None
        self.__intnums_sparse = None
        self.__chern = {}
        self.__chern_in_glsm = {}
        self.__mori_cone = None
        self.__toric_kahler_cone = None
        self.__mori_cone_not_in_basis = None
        self.__e_polynomial = None
        self.__Cayley_Polytope = None
        self.__hodge_numbers_nonstringy = None
        self.__hodge_numbers_stringy = None
        self.__mirror = None
        # the maximal cones meeting Y and the rays missing Y (depend on the fan only), and the caps keyed by `restrict_to_Y`
        self.__cap_data = None
        self.__mori_cone_cap = {}

    def __repr__(self) -> str:
        return (f"A Calabi-Yau complete intersection of codimension {self.__r} and dimension {self.dim()} in a "
                f"{self.__n}-dimensional toric variety with {self.__N} rays")

    # basic data
    # ----------
    def vectors_ambient(self) -> np.ndarray:
        """
        **Description:**
        Returns the ray generators, one per row, ordered by label 1, ..., N.
        **Returns:**
        - `np.ndarray`: The (N, dim X) integer array of rays.
        """
        return self.__V.copy()

    def divisors(self) -> np.ndarray:
        """
        **Description:**
        Returns the defining divisors as coefficient vectors in the prime toric divisors, after the shifts of the
        initialization (they sum to (1, ..., 1), with coefficients 0 and 1 if `is_partition`).
        **Returns:**
        - `np.ndarray`: The (r, N) integer array, one divisor per row.
        """
        return self.__divisors.copy()

    def ambient_dim(self) -> int:
        """
        **Description:**
        Returns the dimension of the ambient toric variety.
        **Returns:**
        - `int`: dim X.
        """
        return self.__n

    def polytope(self) -> Polytope:
        if self.__polytope is None:
            self.__polytope=Polytope(self.__V)
        return self.__polytope

    def codim(self) -> int:
        """
        **Description:**
        Returns the codimension r of Y in X, i.e. the number of defining divisors.
        **Returns:**
        - `int`: The codimension.
        """
        return self.__r

    def dim(self) -> int:
        """
        **Description:**
        Returns the dimension of Y.
        **Returns:**
        - `int`: dim Y = dim X - r.
        """
        return self.__n - self.__r

    # fan
    # ---
    def _checked_fan(self, fan: Fan) -> Fan:
        """
        **Description:**
        Verifies that a fan is simplicial, that its ray labels are 1, ..., N and all used, and that its rays are the
        rays of Y in the same order.
        **Arguments:**
        - `fan (Fan)`: The fan.
        **Raises:**
        - `ValueError`: Raised if one of the tests fails.
        **Returns:**
        - `Fan`: The fan.
        """
        labels = tuple(int(l) for l in fan.labels)
        if labels != tuple(int(l) for l in fan.used_labels) or labels != tuple(range(1, len(labels) + 1)):
            raise ValueError("The ray labels of the fan must be 1,...,N and every ray must be used by a cone "
                             "(e.g. build the fan from VectorConfiguration(rays) or use COF.reorder_fan).")
        if not fan.is_triangulation():
            raise ValueError("The fan must be simplicial.")
        if not np.array_equal(np.asarray(fan.vectors(), dtype=int), self.__V):
            raise ValueError("The rays of the fan differ from the rays of Y.")
        return fan

    def fan(self) -> Fan:
        """
        **Description:**
        The simplicial toric fan of the ambient variety. If none was given, it is constructed on the first call (as in
        `FT_CY.CY_orientifold.orbifold_toric_fan`): if the Newton polytopes of the divisors have a full-dimensional
        Minkowski sum whose normal fan (`COF.normal_fan`) has all its rays among the rays of Y, that normal fan is made
        simplicial (`COF.make_simplicial`) and refined by stellar subdivisions at the remaining rays (`COF.refine_fan`),
        so that the divisors are nef on it if they are nef on any fan over these rays; otherwise a regular
        triangulation of the rays (`VectorConfiguration.triangulate`) is used, with a warning, and the divisors need
        not be nef on it.
        **Raises:**
        - `ValueError`: Raised if a defining divisor has no global sections or the constructed fan does not pass
          `_checked_fan`.
        **Returns:**
        - `Fan`: The fan, with ray labels 1, ..., N in the order of `vectors_ambient`. A different fan can be set
          with `set_fan`.
        """
        if self.__fan is None:
            if self.polytope().is_reflexive():
                self.__fan=COF.reorder_fan(COF.refine_fan(COF.face_fan(self.polytope(),simplicial=True),self.__V),self.__V)
            else:
                self.__fan=VectorConfiguration(self.__V).triangulate()
            # polytopes = self.newton_polytopes()
            # if any(len(P.points()) == 0 for P in polytopes):
            #     raise ValueError("A defining divisor has no global sections.")
            # fan = None
            # if self.newton_polytopes_sum().dim() == self.__n:
            #     normal_fan = COF.normal_fan(polytopes)[0]
            #     if COF.contains_rows(self.__V, np.asarray(normal_fan.vectors(), dtype=int)):
            #         fan = COF.reorder_fan(COF.refine_fan(COF.make_simplicial(normal_fan), self.__V), self.__V)
            # if fan is None:
            #     warnings.warn("The rays do not support a fan refining the normal fan of the Newton polytopes; a regular "
            #                   "triangulation is used, on which the divisors need not be nef.")
            #     fan = VectorConfiguration(self.__V).triangulate()
            # self.__fan = self._checked_fan(fan)
        return self.__fan

    def set_fan(self, fan: Fan) -> None:
        """
        **Description:**
        Sets the simplicial toric fan of the ambient variety returned by `fan`, replacing a given or constructed one,
        and resets all quantities computed on the fan: `is_nef_decomposition`, the intersection numbers, the Chern
        tensors, the Mori cone, the E-polynomial and `hodge_numbers_nonstringy`. The fan must be over the rays of Y
        (`vectors_ambient`); if its rays are ordered or labelled differently, it is relabelled with `COF.reorder_fan`
        so that label i refers to the i-th row of `vectors_ambient`. The divisors, `basis`, `glsm`, the Newton
        polytopes and the stringy Hodge numbers do not depend on the fan and are kept.
        **Arguments:**
        - `fan (Fan)`: A simplicial fan over the rays of Y, using every ray.
        **Raises:**
        - `TypeError`: Raised if `fan` is not a `Fan`.
        - `ValueError`: Raised if the rays of the fan are not those of Y, or the fan is not simplicial or does not use
          every ray (`_checked_fan`).
        **Returns:**
        - `None`
        """
        if not isinstance(fan, Fan):
            raise TypeError(f"Expected a cytools.vector_config.fan.Fan, got {type(fan).__name__}.")
        V = np.asarray(fan.vectors(), dtype=int)
        if V.shape != self.__V.shape or not np.array_equal(np.unique(V, axis=0), np.unique(self.__V, axis=0)):
            raise ValueError("The rays of the fan differ from the rays of Y (`vectors_ambient`).")
        if not np.array_equal(V, self.__V) or tuple(int(l) for l in fan.labels) != tuple(range(1, self.__N + 1)):
            fan = COF.reorder_fan(fan, self.__V)
        self.__fan = self._checked_fan(fan)
        self.__is_nef_decomposition = None
        self.__intersection_numbers = None
        self.__intersection_numbers_in_glsm_basis = None
        self.__intnums_sparse = None
        self.__chern = {}
        self.__chern_in_glsm = {}
        self.__mori_cone = None
        self.__mori_cone_not_in_basis = None
        self.__cap_data = None
        self.__mori_cone_cap = {}
        self.__e_polynomial = None
        self.__hodge_numbers_nonstringy = None

    def has_fan(self) -> bool:
        """
        **Description:**
        Whether the fan of the ambient variety is already known, i.e. was given at initialization, set with `set_fan`
        or constructed by an earlier call of `fan`. No fan is constructed.
        **Returns:**
        - `bool`: `True` if `fan` returns a fan without constructing one.
        """
        return self.__fan is not None

    # divisor properties
    # ------------------
    def is_partition(self) -> bool:
        """
        **Description:**
        Whether the divisors (after the shifts of the initialization) have coefficients 0 and 1 only, i.e. whether
        they are the sums of the prime toric divisors of a partition of the rays. As `FT_CY.F_Theory_Uplift.is_partition`.
        **Returns:**
        - `bool`: Whether the divisors form a partition.
        """
        return self.__is_partition

    def is_nef_decomposition(self) -> bool:
        """
        **Description:**
        Whether every defining divisor is Cartier and nef, i.e. whether the divisors form a nef decomposition of the
        anticanonical class. The result is cached and reset by `set_fan`.
        If a fan is known (`has_fan`), this is tested on it (`COF.is_Cartier`, `COF.is_nef`), as
        `FT_CY.F_Theory_Uplift.is_nef_decomposition` for an ambient triangulation.
        If no fan is known and the polytope Nabla of the rays (`polytope`) is reflexive, no fan is constructed: the
        divisors are Cartier and nef on the face fan of Nabla, and on every fan refining it such as the one `fan`
        constructs, iff the Minkowski sum of their Newton polytopes (`newton_polytopes_sum`) is the polar polytope
        Nabla^* (Batyrev-Borisov). Indeed the support functions psi_a of the Newton polytopes satisfy
        psi_a(v) >= -a^(a)_v on every ray v, the divisors sum to 1 and the support function of Nabla^* is -1 on every
        ray, so equality of the polytopes forces psi_a(v) = -a^(a)_v, and concave functions whose sum is linear on the
        cones of the face fan are linear there; conversely Newton polytopes of nef divisors add up to the one of their
        sum. This does not need coefficients 0 and 1. Only vertices are compared (`_polar_vertices`,
        `_newton_polytopes_sum_vertices`), so neither polytope is constructed as a `Polytope`.
        Otherwise (no fan and Nabla not reflexive) the fan is constructed and the divisors are tested on it.
        **Returns:**
        - `bool`: Whether the divisors form a nef decomposition of the anticanonical class.
        """
        if self.__is_nef_decomposition is None:
            if self.__fan is None and self.polytope().is_reflexive():
                try:
                    polar = self._polar_vertices()
                    minkowski_sum = self._newton_polytopes_sum_vertices()
                    self.__is_nef_decomposition = bool(np.array_equal(np.unique(polar, axis=0), np.unique(minkowski_sum, axis=0)))
                except ValueError:
                    # a divisor without global sections is not nef
                    self.__is_nef_decomposition = False
            else:
                fan = self.fan()
                self.__is_nef_decomposition = all(bool(COF.is_Cartier(fan, d)[0]) and bool(COF.is_nef(fan, d)) for d in self.__divisors)
        return self.__is_nef_decomposition

    def is_nef_partition(self) -> bool:
        """
        **Description:**
        Whether the divisors form a partition (`is_partition`) and a nef decomposition (`is_nef_decomposition`), as
        `FT_CY.F_Theory_Uplift.is_nef_partition`.
        **Returns:**
        - `bool`: Whether the divisors form a nef partition.
        """
        return self.is_partition() and self.is_nef_decomposition()

    def is_nef(self) -> list[bool]:
        """
        **Description:**
        Whether each defining divisor is nef on the fan `fan` (`COF.is_nef`), which on a simplicial toric variety means
        base-point free, so that the generic complete intersection is quasi-smooth and the Hodge numbers of
        `hodge_numbers` apply. The fan is constructed if needed.
        **Returns:**
        - `list[bool]`: One entry per defining divisor.
        """
        fan = self.fan()
        return [bool(COF.is_nef(fan, d)) for d in self.__divisors]

    def is_favorable(self, check: bool = True) -> bool:
        """
        **Description:**
        Whether no prime toric divisor splits on Y, i.e. whether every D_i ∩ Y has at most one component, with
        `COF.is_favorable`. The components are counted on the open orbit of D_i from the faces of the Newton polytopes of
        the defining divisors cut out by the ray of D_i, without intersection numbers. If the divisors form a nef
        decomposition on the fan `fan` (`is_nef_decomposition`, which needs no fan for a reflexive polytope), they are base-point
        free, so no section vanishes identically on a torus orbit and the base locus check of `COF.is_favorable` always
        passes: it is then run on the rays alone, without the check. Otherwise it is run on the fan with `check`. For a
        complete intersection non-splitting is necessary but not sufficient for favorability, since Pic(Y) can contain
        classes not supported on the toric boundary. `COF.is_favorable` also returns the splitting divisors and their
        numbers of components.
        **Arguments:**
        - `check (bool)`: Whether to verify, if the divisors do not form a nef decomposition, that Y has no components or
          divisors in the base locus of the defining divisors, which the face criterion requires (see
          `COF.is_favorable`). Defaults to `True`.
        **Raises:**
        - `ValueError`: Raised if a defining divisor vanishes identically on some D_i, or if `check` fails.
        **Returns:**
        - `bool`: `True` if no prime toric divisor splits on Y.
        """
        if self.is_nef_decomposition():
            return COF.is_favorable(self.__V, list(self.__divisors), check=False)
        return COF.is_favorable(self.fan(), list(self.__divisors), check=check)

    def newton_polytopes(self) -> list[h_polytope.HPolytope]:
        """
        **Description:**
        The Newton polytopes {m : <m, v_j> >= -a^(i)_j for all j} of the defining divisors (`COF.Newton_Polytope`),
        cached.
        **Returns:**
        - `list[h_polytope.HPolytope]`: One polytope per defining divisor.
        """
        if self.__newton_polytopes is None:
            self.__newton_polytopes = [COF.Newton_Polytope(self.__V, d) for d in self.__divisors]
        return list(self.__newton_polytopes)

    def newton_polytopes_sum(self) -> Polytope:
        """
        **Description:**
        The Minkowski sum of the Newton polytopes of the defining divisors (`Polytope.minkowski_sum`), i.e. the Newton
        polytope of the anticanonical divisor as a sum, cached. As `FT_CY.F_Theory_Uplift.pol_M_sum`.
        **Raises:**
        - `ValueError`: Raised if a defining divisor has no global sections.
        **Returns:**
        - `Polytope`: The Minkowski sum.
        """
        if self.__newton_polytopes_sum is None:
            polytopes = self.newton_polytopes()
            if any(len(P.points()) == 0 for P in polytopes):
                raise ValueError("A defining divisor has no global sections.")
            self.__newton_polytopes_sum = reduce(lambda P, Q: P.minkowski_sum(Q), polytopes)
        return self.__newton_polytopes_sum

    def _newton_polytopes_sum_vertices(self) -> np.ndarray:
        """
        **Description:**
        The vertices of the Minkowski sum of the Newton polytopes (`newton_polytopes_sum`), without constructing the sum
        as a `Polytope` (which enumerates all its lattice points) unless it is already cached: `COF.minkowski_sum_vertices`.
        **Raises:**
        - `ValueError`: Raised if a defining divisor has no global sections.
        **Returns:**
        - `np.ndarray`: The vertices, one per row (not in the order of `newton_polytopes_sum().vertices()`).
        """
        if self.__newton_polytopes_sum is not None:
            return np.asarray(self.__newton_polytopes_sum.vertices(), dtype=int)
        polytopes = self.newton_polytopes()
        if any(len(P.points()) == 0 for P in polytopes):
            raise ValueError("A defining divisor has no global sections.")
        return COF.minkowski_sum_vertices(polytopes)

    def _polar_vertices(self) -> np.ndarray:
        """
        **Description:**
        The vertices of the polar polytope Nabla^* = {m : <m, v> >= -1 for all v in Nabla} of the reflexive polytope Nabla
        of the rays (`polytope`), read off from the inequalities of Nabla: each facet {x : <c, x> + 1 >= 0} of Nabla gives
        the vertex c of Nabla^*. Unlike `polytope().dual()`, this does not construct Nabla^* as a `Polytope`, which
        enumerates all its lattice points. If a facet of Nabla does not have this form, the vertices of `polytope().dual()`
        are returned.
        **Returns:**
        - `np.ndarray`: The vertices of Nabla^*, one per row (not in the order of `polytope().dual().vertices()`).
        """
        ineqs = np.asarray(self.polytope().inequalities(), dtype=int)
        if (ineqs[:, -1] == 1).all():
            return ineqs[:, :-1]
        return np.asarray(self.polytope().dual().vertices(), dtype=int)

    def newton_polytopes_conv(self) -> Polytope:
        """
        **Description:**
        The convex hull of the union of the Newton polytopes of the defining divisors, cached. As
        `FT_CY.F_Theory_Uplift.pol_M_conv`.
        **Raises:**
        - `ValueError`: Raised if a defining divisor has no global sections.
        **Returns:**
        - `Polytope`: The convex hull.
        """
        if self.__newton_polytopes_conv is None:
            polytopes = self.newton_polytopes()
            if any(len(P.points()) == 0 for P in polytopes):
                raise ValueError("A defining divisor has no global sections.")
            vertices = np.concatenate([np.asarray(P.vertices(), dtype=int) for P in polytopes], axis=0)
            self.__newton_polytopes_conv = Polytope(np.unique(vertices, axis=0))
        return self.__newton_polytopes_conv

    def dual(self) -> CICY:
        """
        **Description:**
        The Batyrev-Borisov mirror of the complete intersection. It requires a nef partition of a reflexive polytope:
        Nabla = conv(rays) (`polytope`) reflexive, the divisors a partition (`is_partition`) of the rays into
        E_1, ..., E_r, and the Minkowski sum of their Newton polytopes Delta_1 + ... + Delta_r (`newton_polytopes_sum`)
        equal to the polar polytope Nabla^* = {m : <m, v> >= -1 for all rays v}. The last condition does not need a fan:
        it holds iff every divisor is Cartier and nef on the face fan of Nabla (and then on every refinement of it by
        rays of Nabla), so no fan is constructed, unlike `is_nef_partition`.
        The mirror lives in the toric variety of the reflexive polytope conv(Delta_1 ∪ ... ∪ Delta_r)
        (`newton_polytopes_conv`), which is dual to Nabla_1 + ... + Nabla_r with Nabla_a = conv(0, E_a), and is cut out
        by the dual nef partition: a nonzero lattice point m has the coefficient w_a(m) = -min_{n in Nabla_a} <m, n> in
        the a-th divisor, so that the Newton polytopes of the mirror divisors are the Nabla_a. By the duality the w_a(m)
        are 0 or 1 and sum to 1 for every m, i.e. they form a partition (a nonzero lattice point m lies in exactly one
        Delta_a, the one with w_a(m) = 1). The mirror is initialized like any CICY from these points and divisors, so no
        fan is set, and the constructor keeps this partition.
        **Raises:**
        - `ValueError`: Raised if the divisors do not form a nef partition of a reflexive polytope.
        - `RuntimeError`: Raised if the dual divisors do not form a partition, which the duality excludes.
        **Returns:**
        - `CICY`: The mirror complete intersection.
        """
        if not self.__is_partition:
            raise ValueError("The divisors do not form a partition, so they are not a nef partition.")
        if not self.polytope().is_reflexive():
            raise ValueError("The polytope of the rays is not reflexive, so there is no Batyrev-Borisov mirror.")
        # polar = np.asarray(COF.Newton_Polytope(self.__V, np.ones(self.__N, dtype=int)).vertices(), dtype=int)
        # minkowski_sum = np.asarray(self.newton_polytopes_sum().vertices(), dtype=int)
        # if not np.array_equal(np.unique(polar, axis=0), np.unique(minkowski_sum, axis=0)):
        #     raise ValueError("The Minkowski sum of the Newton polytopes is not the polar polytope, so the divisors are not "
        #                      "nef and do not form a nef partition.")
        parts = [self.__V[d == 1] for d in self.__divisors]
        dual_partition = lambda P: np.array([-(P @ E.T).min(axis=1, initial=0) for E in parts], dtype=int)
        points = np.asarray(self.newton_polytopes_conv().points(), dtype=int)
        points = points[points.any(axis=1)]
        divisors = dual_partition(points)
        if not (np.isin(divisors, (0, 1)).all() and (divisors.sum(axis=0) == 1).all()):
            raise RuntimeError("The dual divisors do not form a partition.")
        dual_cicy = CICY(points, divisors)
        return dual_cicy

    # bases
    # -----
    def _independent_rows(self) -> np.ndarray:
        """
        **Description:**
        Zero-based indices of dim X linearly independent rays, chosen by a QR decomposition with column pivoting of
        the rays (as in `UF.divisor_in_zero_one_rep`), which costs O(N dim^2) and, unlike a search through subsets of
        rays, does not depend on the order of the rays. They need not form a lattice basis, which the rays may not
        contain (e.g. for mirror polytopes); this suffices for `_partition_representatives`. Their independence is
        confirmed exactly by an integer determinant.
        **Raises:**
        - `RuntimeError`: Raised if the chosen rays are not linearly independent (excluded, since the rays span).
        **Returns:**
        - `np.ndarray`: The sorted indices.
        """
        _, _, pivots = qr(self.__V.T.astype(float), mode="economic", pivoting=True)
        rows = np.sort(pivots[:self.__n])
        if int(fmpz_mat(self.__V[rows].tolist()).det()) == 0:
            raise RuntimeError("The rays chosen by the pivoted QR decomposition are not linearly independent.")
        return rows

    def basis(self) -> np.ndarray:
        """
        **Description:**
        One-indexed labels of the prime toric divisors forming a Z-basis of the class group of X (by default
        `COF.basis_homology(rays)`, or the labels given to `set_basis`). Tensors "in basis" are first restricted to these
        divisors (positions in this array, one-indexed) and then transformed to the GLSM basis of `glsm`.
        **Returns:**
        - `np.ndarray`: The N - dim X basis labels.
        """
        if self.__basis is None:
            self.__basis = np.asarray(COF.basis_homology(self.__V), dtype=int)
        return self.__basis.copy()

    def set_basis(self, labels: ArrayLike) -> None:
        """
        **Description:**
        Sets the prime toric divisor basis used by `basis`. The rays not in the basis must form a lattice basis, so
        that the basis divisors generate the class group (the criterion of `COF.basis_homology`). If a GLSM charge matrix
        was set with `set_glsm`, it must be invertible on the new basis columns; the default GLSM charge matrix is
        recomputed.
        **Arguments:**
        - `labels (ArrayLike)`: N - dim X distinct one-indexed labels. Their order fixes the basis positions.
        **Raises:**
        - `ValueError`: Raised if the labels are not valid or the complementary rays are not a lattice basis.
        **Returns:**
        - `None`
        """
        labels = np.asarray(labels, dtype=int).reshape(-1)
        N, n = self.__N, self.__n
        if len(labels) != N - n or len(set(labels.tolist())) != N - n or (labels < 1).any() or (labels > N).any():
            raise ValueError(f"The basis must consist of {N - n} distinct labels in 1,...,{N}.")
        complement = np.array(sorted(set(range(1, N + 1)) - set(labels.tolist())), dtype=int)
        if abs(int(fmpz_mat(self.__V[complement - 1].tolist()).det())) != 1:
            raise ValueError("The rays not in the basis must form a lattice basis.")
        if self.__glsm is not None and np.linalg.matrix_rank(self.__glsm[:, labels - 1].astype(float)) < N - n:
            raise ValueError("The GLSM charge matrix set with `set_glsm` is singular on the new basis columns.")
        self.__basis = labels.copy()
        self.__glsm_default = None
        self.__intersection_numbers_in_glsm_basis = None
        self.__intnums_sparse = None
        self.__chern_in_glsm = {}
        self.__mori_cone = None
        self.__mori_cone_cap = {}

    def glsm(self) -> np.ndarray:
        """
        **Description:**
        The GLSM charge matrix Q (rows: U(1) charges, columns: prime toric divisors, Q @ rays = 0) whose rows define
        the divisor basis J_a used for tensors "in basis": D_j = sum_a Q_aj J_a. By default it is the charge matrix in
        the prime toric basis of `basis`, i.e. Q restricted to the basis columns is the identity, so that the GLSM
        basis coincides with the prime toric basis. A different one can be set with `set_glsm`.
        **Returns:**
        - `np.ndarray`: The (N - dim X, N) charge matrix.
        """
        if self.__glsm is not None:
            return self.__glsm.copy()
        if self.__glsm_default is None:
            b = self.basis() - 1
            c = np.array(sorted(set(range(self.__N)) - set(b.tolist())), dtype=int)
            Q = np.zeros((self.__N - self.__n, self.__N), dtype=int)
            Q[:, b] = np.eye(len(b), dtype=int)
            Qc = -self.__V[b] @ np.linalg.inv(self.__V[c].astype(float))
            Q[:, c] = np.rint(Qc).astype(int)
            if not np.allclose(Qc, Q[:, c], atol=1e-8, rtol=0) or (Q @ self.__V).any():
                raise RuntimeError("Could not construct the GLSM charge matrix in the prime toric basis.")
            self.__glsm_default = Q
        return self.__glsm_default.copy()

    def set_glsm(self, Q: ArrayLike) -> None:
        """
        **Description:**
        Sets the GLSM charge matrix used by `glsm` (e.g. a saturated or symmetric-adapted charge matrix as `Qsat` of
        `FT_CY.F_Theory_Uplift`). Tensors "in basis" are transformed to the basis of its rows by
        `COF.tensor_symm_in_basis`, which inverts Q on the columns of `basis`.
        **Arguments:**
        - `Q (ArrayLike)`: A (N - dim X, N) matrix whose rows are linear relations among the rays and which is
          invertible on the columns of `basis`.
        **Raises:**
        - `ValueError`: Raised if Q has the wrong shape, its rows are not relations among the rays, or it is singular on
          the basis columns.
        **Returns:**
        - `None`
        """
        Q = np.asarray(Q)
        if Q.shape != (self.__N - self.__n, self.__N):
            raise ValueError(f"Q must have shape {(self.__N - self.__n, self.__N)}, got {Q.shape}.")
        if not np.allclose(Q.astype(float) @ self.__V, 0, atol=1e-8, rtol=0):
            raise ValueError("The rows of Q must be linear relations among the rays (Q @ rays = 0).")
        if np.linalg.matrix_rank(Q[:, self.basis() - 1].astype(float)) < self.__N - self.__n:
            raise ValueError("Q must be invertible on the columns of `basis`.")
        self.__glsm = Q.copy()
        self.__intersection_numbers_in_glsm_basis = None
        self.__intnums_sparse = None
        self.__chern_in_glsm = {}
        self.__mori_cone = None
        self.__mori_cone_cap = {}

    # intersection theory
    # -------------------
    def intersection_numbers(self, in_glsm_basis: bool = False, in_prime_toric_basis: bool=False, tol: float = 1e-5, decimals: int = 10) -> dict[tuple[int, ...], int | float]:
        """
        **Description:**
        Intersection numbers of the restricted prime toric divisors on Y, i.e. the ambient intersection products
        D_{a_1} ... D_{a_dim Y} D^(1) ... D^(r) on the fan `fan` (`COF.subvariety_intersection_numbers`), either in terms
        of all prime toric divisors or in the GLSM basis of `glsm` (via the prime toric basis `basis`,
        `COF.tensor_symm_in_basis`). The values `tol` and `decimals` only matter on the first call, which caches the
        prime toric result.
        **Arguments:**
        - `in_glsm_basis (bool)`: Whether to express the result in the GLSM basis. Defaults to `False`.
        - `in_prime_toric_basis (bool)`: Whether to restrict the result to the prime toric basis `basis` instead
          (ignored if `in_glsm_basis`). Defaults to `False`.
        - `tol (float)`: Rounding tolerance, see `COF.subvariety_intersection_numbers`. Defaults to `1e-5`.
        - `decimals (int)`: Number of decimals to round to. Defaults to `10`.
        **Returns:**
        - `dict[tuple[int, ...], int | float]`: The intersection numbers keyed by sorted one-indexed label tuples
          (prime toric labels, or basis positions with `in_glsm_basis` or `in_prime_toric_basis`); absent keys
          are zero.
        """
        if self.__intersection_numbers is None:
            self.__intersection_numbers = COF.subvariety_intersection_numbers(self.fan(), list(self.__divisors), tol=tol, decimals=decimals)
        # K = dict(self.__intersection_numbers)
        if in_glsm_basis:
            if self.__intersection_numbers_in_glsm_basis is None:
                self.__intersection_numbers_in_glsm_basis=COF.tensor_symm_in_basis(self.__intersection_numbers, self.basis(), self.glsm(), tol=tol, in_prime_basis=False)
            return self.__intersection_numbers_in_glsm_basis
        if in_prime_toric_basis:
            return COF.tensor_symm_in_basis(self.__intersection_numbers,self.basis())
        return self.__intersection_numbers

    def toric_chern_class(self, n: int, in_glsm_basis: bool = False) -> int | dict[tuple[int, ...], int] | dict[int, int]:
        """
        **Description:**
        The Chern tensor of c_n(Y) by torus localization on the fan `fan` (`COF.toric_chern_class`): from
        c(TY) = c(TX) / ((1 + D^(1)) ... (1 + D^(r))) the numbers T_{a_1..a_m} = int_Y c_n(Y) D_{a_1} ... D_{a_m} with
        m = dim Y - n, in terms of the prime toric divisors or in the GLSM basis of `glsm`. For n = dim Y this is the
        localization value of int_Y c_top(Y), which differs from the topological Euler characteristic `chi` if Y has
        orbifold singularities.
        **Arguments:**
        - `n (int)`: The degree of the Chern class, between 0 and dim Y.
        - `in_glsm_basis (bool)`: Whether to express the tensor in the GLSM basis (ignored for n = dim Y). Defaults
          to `False`.
        **Raises:**
        - `ValueError`: Raised if n is not between 0 and dim Y.
        **Returns:**
        - `int | dict[tuple[int, ...], int] | dict[int, int]`: A number if n = dim Y, {i: value} if n = dim Y - 1 and
          {sorted index tuple: value} otherwise, with one-indexed prime toric labels or GLSM indices; vanishing entries
          are omitted.
        """
        if n not in self.__chern:
            self.__chern[n] = COF.toric_chern_class(self.fan(), self.__divisors, n)
        c = self.__chern[n]
        if not isinstance(c, dict):
            return c
        c = dict(c)
        if in_glsm_basis:
            if self.__chern_in_glsm.get(n) is None:
                self.__chern_in_glsm[n] = COF.tensor_symm_in_basis(self.__chern[n], self.basis(), self.glsm(), in_prime_basis=False)
            return self.__chern_in_glsm.get(n)
        return self.__chern.get(n)

    # Mori cone and Gopakumar-Vafa invariants
    # ---------------------------------------
    def mori_cone(self, in_basis: bool = True) -> Cone:
        """
        **Description:**
        The Mori cone of the ambient toric phase `fan`, as `ToricVariety.mori_cone` of CYTools. It is generated by the
        wall curves of the fan (the secondary-cone hyperplane normals, i.e. the linear relations among the rays across
        each wall). In basis they are written in the GLSM basis of `glsm`, i.e. in the basis of the rows of Q
        (`COF.mori_cone_in_glsm_basis`), as `mori_cone_face_d7` of `FT_CY.F_Theory_Uplift` without the restriction to
        the D7 rows; the dual of this cone is the Kahler cone of X. Not in basis they are the relations themselves,
        i.e. a curve C has the coordinates C . D_j with all prime toric divisors, and the cone is not full-dimensional.
        The generators of both cones are in the same order, those not in basis being `mori_cone().rays() @ glsm()`.
        Cached; the cone in basis is reset by `set_basis` and `set_glsm`.
        **Arguments:**
        - `in_basis (bool)`: Whether to express the cone in the GLSM basis of `glsm` instead of all prime toric
          divisors. Defaults to `True`.
        **Returns:**
        - `Cone`: The Mori cone in R^(N - dim X), with rays in the coordinates dual to the rows of `glsm`, or the
          (N - dim X)-dimensional Mori cone in R^N if `in_basis` is `False`.
        """
        if not in_basis:
            if self.__mori_cone_not_in_basis is None:
                self.__mori_cone_not_in_basis = Cone(rays=np.asarray(self.fan().secondary_cone_hyperplanes()))
            return self.__mori_cone_not_in_basis
        if self.__mori_cone is None:
            self.__mori_cone = COF.mori_cone_in_glsm_basis(self.glsm(), self.fan())
        return self.__mori_cone

    def _cap_data(self) -> tuple[list[np.ndarray], np.ndarray]:
        """
        **Description:**
        The toric data of the Mori cone cap (`mori_cone_cap`), cached and reset by `set_fan`: the maximal cones s among the
        cones of the fan `fan` whose torus orbits O(s) meet Y, and the rays whose prime toric divisors miss Y. On O(s) the
        defining sections reduce to the monomials on faces of their Newton polytopes, and O(s) meets the generic Y iff these
        faces satisfy Bernstein's criterion (`COF.intersecting_cones` with `closure=False`). Only cones of dimension <= dim Y
        can meet Y, since Y ∩ O(s) has dimension dim Y - dim s. Every orbit meeting Y is the orbit of a face of some s, so Y
        lies in the union U of the affine charts U_s. A ray meets Y iff it lies in one of the cones s, since D_v is the union
        of the orbits of the cones containing v.
        **Raises:**
        - `ValueError`: Raised if no cone of the fan meets Y.
        **Returns:**
        - `tuple[list[np.ndarray], np.ndarray]`: The zero-based ray indices of the maximal cones s, and the sorted zero-based
          indices of the rays missing Y.
        """
        if self.__cap_data is None:
            fan, d = self.fan(), self.dim()
            candidates = [c for k in range(1, d + 1) for c in fan.cones(dim=k)]
            meet = {frozenset(int(l) for l in c)
                    for c in COF.intersecting_cones(fan, cones=candidates, divisors=list(self.__divisors), closure=False)}
            if not meet:
                raise ValueError("No cone of the fan meets Y.")
            # a cone is maximal iff it is not a proper face of another cone meeting Y
            proper_faces = {frozenset(f) for t in meet for k in range(1, len(t)) for f in combinations(t, k)}
            cones = [np.array(s, dtype=int) - 1 for s in sorted(tuple(sorted(s)) for s in meet if s not in proper_faces)]
            missing = np.setdiff1d(np.arange(self.__N), np.concatenate(cones))
            self.__cap_data = (cones, missing)
        cones, missing = self.__cap_data
        return [s.copy() for s in cones], missing.copy()

    def _cap_generators(self, rows: np.ndarray | None, restrict_to_Y: bool) -> np.ndarray:
        """
        **Description:**
        Generators of the sum over the cones s of `_cap_data` of the cones C_s ∩ L, with
            C_s = {x : (x Q)_v >= 0 for every ray v not in s}
        in the GLSM coordinates x of the rows of Q = `glsm()`, intersected with (x Q)_v = 0 for the rays v missing Y if
        `restrict_to_Y`, and L = {x : x_a = 0 for the rows a not in `rows`} (everything if `rows` is `None`). Each C_s ∩ L is
        computed with ppl (`_cone_generators`) directly in the coordinates of the rows in L.
        **Arguments:**
        - `rows (np.ndarray | None)`: Zero-based rows of Q spanning L, or `None` for all rows.
        - `restrict_to_Y (bool)`: Whether to impose (x Q)_v = 0 for the rays v missing Y.
        **Raises:**
        - `ValueError`: Raised if the GLSM charge matrix is not integral.
        **Returns:**
        - `np.ndarray`: The distinct nonzero primitive generators, one per row, in the coordinates of the rows in L.
        """
        Q = self.glsm()
        Qi = np.rint(Q).astype(np.int64)
        if not np.array_equal(Q, Qi):
            raise ValueError("The Mori cone cap needs an integral GLSM charge matrix.")
        A = Qi if rows is None else Qi[rows]
        cones, missing = self._cap_data()
        # the rays missing Y lie in no cone s, so (x Q)_v >= 0 is already imposed for them; adding <= 0 makes it an equality
        equalities = -A[:, missing].T if restrict_to_Y else np.zeros((0, A.shape[0]), dtype=np.int64)
        everything = np.arange(self.__N)
        G = np.vstack([_cone_generators(np.vstack([A[:, np.setdiff1d(everything, s)].T, equalities]), A.shape[0])
                       for s in cones])
        return np.unique(G[G.any(axis=1)], axis=0)

    def mori_cone_cap(self, in_basis: bool = True, restrict_to_Y: bool = True) -> Cone:
        """
        **Description:**
        The Mori cone cap of Y: an outer approximation of the cone of curves of Y (pushed forward to X) computed from toric
        data, generalizing `CalabiYau.mori_cone_cap` of CYTools from hypersurfaces to complete intersections. With the cones
        s of `_cap_data` (the maximal cones of `fan` whose torus orbits meet Y) it is the sum
            M_cap = sum_s C_s,   C_s = {x : (x Q)_v >= 0 for every ray v not in s},
        in the GLSM coordinates x of the rows of Q = `glsm()`, so that x Q are the intersection numbers with the prime toric
        divisors. It contains every curve C ⊂ Y: a divisor D = sum_v h_v D_v that is non-negative on M_cap is non-negative
        on each C_s, so by Farkas there is a character m_s with <m_s, v> + h_v >= 0 for all rays v, with equality on s. The
        section chi^(m_s) of O(D) then does not vanish on the affine chart U_s, so O(D) is globally generated on
        U = ∪_s U_s ⊇ Y and D.C >= 0. Conversely M_cap lies in the toric Mori cone of every complete simplicial fan over the
        rays containing the cones s (C_s lies in C_sigma for every maximal cone sigma containing s), in particular in
        `mori_cone`, which is the same sum over all maximal cones of the fan. Y only depends on the fan through the cones s,
        e.g. for a nef partition of a reflexive polytope on the triangulation of the faces of dimension <= dim Y - 1, and so
        does M_cap. For a hypersurface in the toric variety of a fine regular star triangulation of a 4d reflexive polytope
        it agrees with `CalabiYau.mori_cone_cap`, which uses a smaller but sufficient set of circuits.
        With `restrict_to_Y` it is intersected with (x Q)_v = 0 for the rays v whose prime toric divisors miss Y
        (`_cap_data`), since every curve in Y has degree 0 on them. These rays lie in no cone s, so (x Q)_v >= 0 on all of
        M_cap and the intersection is a face of M_cap, the sum of the faces C_s ∩ {(x Q)_v = 0}. It only changes the cone if
        Y misses some prime toric divisor, e.g. for rays kept with `keep_all`.
        The generators are not reduced to the extremal rays (`Cone.extremal_rays`). Cached; reset by `set_fan`, `set_basis`
        and `set_glsm`.
        **Arguments:**
        - `in_basis (bool)`: Whether to express the cone in the GLSM basis of `glsm` instead of all prime toric divisors
          (the intersection numbers x Q). Defaults to `True`.
        - `restrict_to_Y (bool)`: Whether to impose degree 0 on the prime toric divisors missing Y. Defaults to `True`.
        **Raises:**
        - `ValueError`: Raised if no cone of the fan meets Y or the GLSM charge matrix is not integral.
        **Returns:**
        - `Cone`: The Mori cone cap, in R^(N - dim X) in the GLSM basis, or in R^N if `in_basis` is `False`.
        """
        key = bool(restrict_to_Y)
        if key not in self.__mori_cone_cap:
            self.__mori_cone_cap[key] = Cone(rays=self._cap_generators(None, key))
        cap = self.__mori_cone_cap[key]
        if in_basis:
            return cap
        return Cone(rays=cap.rays() @ np.rint(self.glsm()).astype(np.int64))

    def mori_cone_face(self, sub_rows: ArrayLike, mori_cone_cap: bool = True, as_face_in_higher_dim_ambient: bool = False,
                       check_face: bool | Literal["face"] = True, restrict_to_Y: bool = True,
                       method: Literal["auto", "local", "full"] = "auto") -> Cone:
        """
        **Description:**
        The face of the Mori cone cap `mori_cone_cap` (or, with `mori_cone_cap=False`, of the toric Mori cone `mori_cone`)
        cut out by the curve classes in the row span L of the rows `sub_rows` of `glsm`, i.e. by the classes x with x_a = 0
        for all other rows a, as `COF.mori_cone_in_glsm_basis` with `sub_rows` (e.g. the D7 rows of `Qsat` in
        `CICY_orientifold.mori_cone_face_d7`). The intersection M ∩ L of the cone M with L is only a face if `check_face`
        certifies it (`COF.mori_cone_in_glsm_basis`, `COF.mori_face_certificate`). For the cap there are two methods:
        - "full": the generators of the whole cap (`mori_cone_cap(in_basis=False)`) are passed to
          `COF.mori_cone_in_glsm_basis`, which keeps those in L and runs the check `check_face` on them.
        - "local": if M ∩ L is a face of M = sum_s C_s (see `mori_cone_cap`), exposed by a divisor h vanishing on L, then
          h >= 0 on every C_s and C_s ∩ h^⊥ = C_s ∩ L, so M ∩ L = sum_s (C_s ∩ L). Each C_s ∩ L is computed in the
          len(sub_rows) coordinates of L, without the full cap. The face property is certified on the toric Mori cone
          (`COF.mori_face_certificate` with the strict LP on the wall curves of `fan`): the cap lies in the toric Mori cone,
          so a divisor vanishing on L, non-negative on the toric Mori cone and positive on its generators outside L also
          exposes M ∩ L in the cap (with or without `restrict_to_Y`). This certificate is sufficient, not necessary: it can
          fail although M ∩ L is a face of the smaller cap. With `check_face`, a warning is issued if it fails, since the
          result can then be strictly smaller than M ∩ L.
        - "auto": "local" if the toric certificate exists, otherwise "full". The certificate is computed even if
          `check_face` is `False`, to choose the method.
        When M ∩ L is a face both methods give the same cone, but their generating sets can differ; neither is reduced to
        the extremal rays.
        **Arguments:**
        - `sub_rows (ArrayLike)`: Zero-based indices of the rows of `glsm` spanning L.
        - `mori_cone_cap (bool)`: Whether to take the face of `mori_cone_cap` instead of `mori_cone`. Defaults to `True`.
        - `as_face_in_higher_dim_ambient (bool)`: Whether to return the face in the coordinates of all rows of `glsm`
          instead of those of the rows `sub_rows`. Defaults to `False`.
        - `check_face (bool | Literal["face"])`: The face check of `COF.mori_cone_in_glsm_basis`: `True` (strict: M ∩ L is
          a face), `"face"` (the generators in L span a face) or `False`. Defaults to `True`.
        - `restrict_to_Y (bool)`: See `mori_cone_cap`. Ignored for the toric Mori cone. Defaults to `True`.
        - `method (Literal["auto", "local", "full"])`: See above. Ignored for the toric Mori cone. Defaults to `"auto"`.
        **Raises:**
        - `ValueError`: Raised if `sub_rows` are not distinct rows of `glsm`, `method` or `check_face` is invalid, or no
          nonzero curve class of the cone lies in L.
        **Returns:**
        - `Cone`: The face, in the coordinates of the rows `sub_rows` of `glsm` (or of all rows).
        """
        Q = self.glsm()
        sub = np.asarray(sub_rows, dtype=int).ravel()
        if len(set(sub.tolist())) != len(sub) or (sub < 0).any() or (sub >= Q.shape[0]).any():
            raise ValueError(f"`sub_rows` must be distinct row indices of the GLSM charge matrix (0, ..., {Q.shape[0] - 1}).")
        if method not in ("auto", "local", "full"):
            raise ValueError(f'`method` must be "auto", "local" or "full", got {method!r}.')
        if not (isinstance(check_face, (bool, np.bool_)) or check_face == "face"):
            raise ValueError(f'`check_face` must be True, False or "face", got {check_face!r}.')
        if not mori_cone_cap:
            return COF.mori_cone_in_glsm_basis(Q, self.fan(), sub_rows=sub, check_face=check_face,
                                              as_face_in_higher_dim_ambient=as_face_in_higher_dim_ambient)
        certified = None
        if method == "auto" or (method == "local" and check_face):
            certified = COF.mori_face_certificate(Q, self.mori_cone(in_basis=False).rays(), sub, strict=True) is not None
        if method == "full" or (method == "auto" and not certified):
            return COF.mori_cone_in_glsm_basis(Q, H=self.mori_cone_cap(in_basis=False, restrict_to_Y=restrict_to_Y).rays(),
                                              sub_rows=sub, check_face=check_face,
                                              as_face_in_higher_dim_ambient=as_face_in_higher_dim_ambient)
        if certified is False:
            warnings.warn("No face certificate on the toric Mori cone: the local face of the Mori cone cap may be strictly "
                          "smaller than the intersection of the cap with the row span of the rows `sub_rows`, and need not be "
                          "a face. Use method='full' to check it on the cap itself.")
        G = self._cap_generators(sub, restrict_to_Y)
        if len(G) == 0:
            raise ValueError("No nonzero curve class of the Mori cone cap lies in the row span of the rows `sub_rows`.")
        if as_face_in_higher_dim_ambient:
            G_full = np.zeros((len(G), Q.shape[0]), dtype=np.int64)
            G_full[:, sub] = G
            G = G_full
        return Cone(rays=G)

    def _compute_gv_gw(self, find_gv: bool, max_deg: int | None, min_points: int | None, target_points: ArrayLike | None,
                       generators: ArrayLike | None, mori_cone_cap: bool, restrict_to_Y: bool, hilbert_basis: bool,
                       grading_vector: ArrayLike | None, prec: int | None) -> list:
        """
        **Description:**
        The shared core of `compute_gv` and `compute_gw`, whose docstrings describe the arguments. It checks the input,
        chooses the generators of the semigroup of curve classes and the grading vector, and calls cygv through
        `COF.compute_gv_h11` with the GLSM charge matrix of `glsm`, the intersection numbers in its basis (zero-based
        triples if dim Y = 3, the surface form `COF.intersection_number_surfaces` if dim Y = 4) and, for r > 1, the
        partition of the rays as nef partition. The semigroup that cygv uses consists of the non-negative integer
        combinations of the generators (curve classes that are no such combination are never computed), truncated by
        `max_deg`, `min_points` or `target_points`. Since cygv silently uses only the first of them that is given, in the
        order `target_points`, `max_deg`, `min_points`, at most one is accepted here. If none is given, cygv takes the
        generators themselves as the complete list of curve classes, the origin first, which is prepended here.
        **Arguments:**
        - `find_gv (bool)`: Whether to compute Gopakumar-Vafa (`True`) or Gromov-Witten (`False`) invariants.
        - The other arguments: see `compute_gv`.
        **Raises:**
        - `NotImplementedError`: Raised if dim Y is not 3 or 4.
        - `ValueError`: Raised if r > 1 and the divisors do not form a partition, if more than one of `max_deg`,
          `min_points` and `target_points` or none of them and no `generators` are given, if `max_deg`, `min_points` or
          `prec` is not a positive integer, if `generators`, `target_points` or `grading_vector` is not an integer array of
          the right shape, if there is no nonzero generator, if no grading vector is found, or if the grading vector is
          not positive on every nonzero generator and target point.
        **Returns:**
        - `list`: The output of cygv, see `compute_gv` and `compute_gw`.
        """
        d, h = self.dim(), self.__N - self.__n
        kind = "Gopakumar-Vafa" if find_gv else "Gromov-Witten"
        if d not in (3, 4):
            raise NotImplementedError(f"{kind} invariants are only implemented for threefolds and fourfolds.")
        if self.__r > 1 and not self.is_partition():
            raise ValueError(f"The divisors must form a (nef) partition to compute {kind} invariants.")
        # truncation of the semigroup: at most one of max_deg, min_points and target_points
        for name, value in (("max_deg", max_deg), ("min_points", min_points), ("prec", prec)):
            if value is not None and (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1):
                raise ValueError(f"`{name}` must be a positive integer, got {value!r}.")
        if target_points is not None:
            target_points = _integer_rows(target_points, h, "target_points")
        given = [name for name, value in (("max_deg", max_deg), ("min_points", min_points), ("target_points", target_points))
                 if value is not None]
        if len(given) > 1:
            raise ValueError(f"At most one of `max_deg`, `min_points` and `target_points` can be given, got {', '.join(given)} "
                             "(cygv would silently use only the first of target_points, max_deg, min_points).")
        if not given and generators is None:
            raise ValueError("Give one of `max_deg`, `min_points` and `target_points`, or the complete list of curve classes "
                             "as `generators`.")
        # generators of the semigroup of curve classes, in the coordinates dual to the rows of glsm()
        cone = None
        if generators is not None:
            gens = _integer_rows(generators, h, "generators")
        else:
            cone = self.mori_cone_cap(in_basis=True, restrict_to_Y=restrict_to_Y) if mori_cone_cap else self.mori_cone()
            gens = _integer_rows(cone.hilbert_basis() if hilbert_basis else cone.rays(), h, "the generators of the Mori cone")
        gens = np.unique(gens[gens.any(axis=1)], axis=0)
        if len(gens) == 0:
            raise ValueError("There is no nonzero generator.")
        # grading vector: positive on every nonzero generator and target point, as cygv requires
        if grading_vector is None:
            grading_vector = (Cone(rays=gens) if cone is None else cone).find_grading_vector()
            if grading_vector is None:
                raise ValueError("No grading vector was found for the cone of the generators.")
        grading_vector = _integer_rows(grading_vector, h, "grading_vector")
        if grading_vector.shape[0] != 1:
            raise ValueError(f"`grading_vector` must be a single vector with {h} entries.")
        grading_vector = grading_vector[0]
        if ((gens @ grading_vector) <= 0).any():
            raise ValueError("The grading vector must have a positive inner product with every nonzero generator.")
        if target_points is not None:
            degrees = target_points @ grading_vector
            if ((degrees < 0) | ((degrees == 0) & target_points.any(axis=1))).any():
                raise ValueError("The grading vector must have a positive inner product with every nonzero target point.")
        if not given:
            # the complete list of curve classes, which cygv requires to start with the origin
            gens = np.vstack([np.zeros((1, h), dtype=np.int64), gens])
        Q = self.glsm()
        IN = self.intersection_numbers(in_glsm_basis=True)
        if d == 3:
            intnums = {tuple(int(i) - 1 for i in key): val for key, val in IN.items()}
        else:
            intnums = COF.intersection_number_surfaces(IN, h)[0]
        nefpart = None if self.__r == 1 else [np.flatnonzero(div).tolist() for div in self.__divisors]
        return COF.compute_gv_h11(gens, grading_vector, Q, intnums, gw=not find_gv,
                                  max_deg=None if max_deg is None else int(max_deg),
                                  min_points=None if min_points is None else int(min_points),
                                  target_points=target_points, nefpart=nefpart,
                                  prec=None if prec is None else int(prec))

    def compute_gv(self, *, max_deg: int | None = None, min_points: int | None = None, target_points: ArrayLike | None = None,
                   generators: ArrayLike | None = None, mori_cone_cap: bool = True, restrict_to_Y: bool = True,
                   hilbert_basis: bool = True, grading_vector: ArrayLike | None = None, prec: int | None = None) -> list:
        """
        **Description:**
        Genus-zero Gopakumar-Vafa invariants of Y by the HKTY procedure of `cygv.compute_gv`, as `compute_d7_gv` of
        `CICY_orientifold`, generalizing `CalabiYau.compute_gvs` of CYTools to complete intersections. The curve classes
        are written in the coordinates dual to the rows of the GLSM charge matrix `glsm` (those of `mori_cone`), and the
        intersection numbers are those of `intersection_numbers(in_glsm_basis=True)`. For codimension r > 1 the divisors
        must form a partition (`is_partition`), which is passed as the nef partition; the result is only meaningful if it
        is a nef partition (`is_nef_partition`).
        cygv computes the invariants of the non-negative integer combinations of the generators only, so classes that are
        no such combination are missed. By default the generators are the Hilbert basis of the Mori cone cap
        `mori_cone_cap`, i.e. all lattice points of the cap are reached; the cap contains every curve class of Y and is
        smaller than the toric Mori cone `mori_cone` of the ambient phase. Exactly one of `max_deg`, `min_points` and
        `target_points` truncates the computation; if none is given, `generators` is the complete list of curve classes.
        **Arguments:**
        - `max_deg (int | None)`: Compute all classes of the semigroup up to this degree with respect to the grading
          vector. Defaults to `None`.
        - `min_points (int | None)`: Compute all classes of the semigroup up to the smallest degree at which there are at
          least this many (including the origin). Defaults to `None`.
        - `target_points (ArrayLike | None)`: Compute the invariants of these curve classes, and of the classes needed for
          them. Defaults to `None`.
        - `generators (ArrayLike | None)`: Generators of the semigroup of curve classes, one per row, used instead of those
          of the Mori cone (`mori_cone_cap`, `restrict_to_Y` and `hilbert_basis` are then ignored). Without `max_deg`,
          `min_points` and `target_points` they are the complete list of curve classes. Defaults to `None`.
        - `mori_cone_cap (bool)`: Whether to take the generators from the Mori cone cap `mori_cone_cap` instead of the
          toric Mori cone `mori_cone`. Defaults to `True`.
        - `restrict_to_Y (bool)`: See `mori_cone_cap`; ignored for the toric Mori cone. Defaults to `True`.
        - `hilbert_basis (bool)`: Whether to use the Hilbert basis of the cone (all of its lattice points are reached)
          instead of its rays as generators (only their non-negative integer combinations are reached). Defaults to
          `True`.
        - `grading_vector (ArrayLike | None)`: An integer vector with positive inner product with every nonzero
          generator (and target point). Defaults to `None`, in which case `Cone.find_grading_vector` of the cone of the
          generators is used.
        - `prec (int | None)`: Number of bits of floating-point precision; `None` uses exact rational arithmetic, which
          cygv recommends since too low a precision makes the computation fail. Defaults to `None`.
        **Raises:**
        - `NotImplementedError`: Raised if dim Y is not 3 or 4.
        - `ValueError`: Raised if r > 1 and the divisors do not form a partition, or if the input is invalid (see
          `_compute_gv_gw`), e.g. if more than one of `max_deg`, `min_points` and `target_points` is given.
        **Returns:**
        - `list`: The output of `cygv.compute_gv`: pairs `(curve class, invariant)` if dim Y = 3, and
          `((curve class, surface index), invariant)` if dim Y = 4, with the surface indices of
          `COF.intersection_number_surfaces`. The invariants are integers; classes with vanishing invariant are omitted.
        """
        return self._compute_gv_gw(True, max_deg, min_points, target_points, generators, mori_cone_cap, restrict_to_Y,
                                   hilbert_basis, grading_vector, prec)

    def compute_gw(self, *, max_deg: int | None = None, min_points: int | None = None, target_points: ArrayLike | None = None,
                   generators: ArrayLike | None = None, mori_cone_cap: bool = True, restrict_to_Y: bool = True,
                   hilbert_basis: bool = True, grading_vector: ArrayLike | None = None, prec: int | None = None) -> list:
        """
        **Description:**
        Genus-zero Gromov-Witten invariants of Y by the HKTY procedure of `cygv.compute_gw`, as `CalabiYau.compute_gws`
        of CYTools. The curve classes, generators, grading and truncation are as in `compute_gv`.
        **Arguments:**
        - All arguments as in `compute_gv`. With `prec`, cygv also sets the global precision of mpmath, and too low a
          precision silently gives wrong invariants.
        **Raises:**
        - `NotImplementedError`: Raised if dim Y is not 3 or 4.
        - `ValueError`: Raised if r > 1 and the divisors do not form a partition, or if the input is invalid (see
          `_compute_gv_gw`).
        **Returns:**
        - `list`: The output of `cygv.compute_gw`: pairs `(curve class, invariant)` if dim Y = 3, and
          `((curve class, surface index), invariant)` if dim Y = 4. The invariants are `fractions.Fraction`s, or
          `mpmath.mpf`s with `prec`.
        """
        return self._compute_gv_gw(False, max_deg, min_points, target_points, generators, mori_cone_cap, restrict_to_Y,
                                   hilbert_basis, grading_vector, prec)

    def chi(self) -> int:
        """
        **Description:**
        The topological Euler characteristic of Y, the alternating sum of the Hodge diamond `hodge_numbers`.
        **Returns:**
        - `int`: chi(Y) = sum_{p,q} (-1)^(p+q) h^{p,q}.
        """
        h = self.hodge_numbers()
        return int((h * (-1) ** np.add.outer(np.arange(len(h)), np.arange(len(h)))).sum())

    # volumes and Kahler metric
    # -------------------------
    def _volume_derivatives(self, tloc: ArrayLike, order: int) -> float | np.ndarray:
        """
        **Description:**
        The derivatives of the volume V(t) = kappa_{a_1...a_d} t^{a_1} ... t^{a_d} / d! of Y (d = dim Y) with respect
        to the Kahler parameters, at the Kahler class J = sum_a t^a J_a in the GLSM basis J_a of `glsm`: V itself
        (order 0), dV/dt^a = kappa_{a b...} t^b ... / (d-1)! (order 1) and d^2V/dt^a dt^b = kappa_{a b c...} t^c ... / (d-2)!
        (order 2). The intersection numbers `intersection_numbers(in_glsm_basis=True)` are contracted as the sparse
        dictionary they are stored in, so the dense h^d tensor is never formed: a sorted key a_1 <= ... <= a_d with value
        kappa stands for d!/|Stab| equal entries of the symmetric tensor (`COF._stabilizer_order`), so it contributes the
        monomial kappa t^{a_1} ... t^{a_d} / |Stab| to V, and the monomials are differentiated slot by slot. The keys
        and the weights kappa/|Stab| are cached, and reset by `set_fan`, `set_basis` and `set_glsm`.
        **Arguments:**
        - `tloc (ArrayLike)`: The Kahler parameters t^a, one per row of `glsm`.
        - `order (int)`: The order of the derivative, 0, 1 or 2.
        **Raises:**
        - `ValueError`: Raised if `tloc` is not a vector of length N - dim X.
        **Returns:**
        - `float | np.ndarray`: The volume, its gradient of shape (N - dim X,) or its Hessian of shape
          (N - dim X, N - dim X).
        """
        t = np.asarray(tloc, dtype=float)
        h, d = self.__N - self.__n, self.dim()
        if t.shape != (h,):
            raise ValueError(f"`tloc` must be a vector of length {h}, one Kahler parameter per row of `glsm`, got shape {t.shape}.")
        if self.__intnums_sparse is None:
            IN = self.intersection_numbers(in_glsm_basis=True)
            keys = np.sort(np.array(list(IN.keys()), dtype=int).reshape(-1, d) - 1, axis=1)
            weights = np.array(list(IN.values()), dtype=float) / COF._stabilizer_order(keys)
            self.__intnums_sparse = (keys, weights)
        keys, weights = self.__intnums_sparse
        tk = t[keys]
        if order == 0:
            return float(weights @ tk.prod(axis=1))
        if order == 1:
            gradient = np.zeros(h)
            for p in range(d):
                gradient += np.bincount(keys[:, p], weights=weights * np.delete(tk, p, axis=1).prod(axis=1), minlength=h)
            return gradient
        hessian = np.zeros((h, h))
        for p, q in permutations(range(d), 2):
            np.add.at(hessian, (keys[:, p], keys[:, q]), weights * np.delete(tk, [p, q], axis=1).prod(axis=1))
        return hessian

    def compute_cy_volume(self, tloc: ArrayLike) -> float:
        """
        **Description:**
        Computes the volume of Y at a location in the Kahler cone, as `CalabiYau.compute_cy_volume` of CYTools: for the
        Kahler class J = sum_a t^a J_a in the GLSM basis of `glsm`, V = int_Y J^d / d! = kappa_{a_1...a_d} t^{a_1} ...
        t^{a_d} / d! with d = dim Y and the intersection numbers `intersection_numbers(in_glsm_basis=True)` on the fan
        `fan`, i.e. kappa_{abc} t^a t^b t^c / 6 for a threefold.
        **Arguments:**
        - `tloc (ArrayLike)`: A vector specifying a location in the Kahler cone, in the coordinates t^a dual to the rows
          of `glsm` (those of `mori_cone`).
        **Raises:**
        - `ValueError`: Raised if `tloc` is not a vector of length N - dim X.
        **Returns:**
        - `float`: The volume of Y at the specified location.
        """
        return self._volume_derivatives(tloc, 0)

    def compute_divisor_volumes(self, tloc: ArrayLike, in_basis: bool = False) -> np.ndarray:
        """
        **Description:**
        Computes the volumes of the divisors of Y at a location in the Kahler cone, as
        `CalabiYau.compute_divisor_volumes` of CYTools: the volume of the basis divisor J_a restricted to Y is
        tau_a = int_Y J_a J^(d-1) / (d-1)! = kappa_{a b_2...b_d} t^{b_2} ... t^{b_d} / (d-1)! with d = dim Y, i.e.
        kappa_{abc} t^b t^c / 2 for a threefold, and that of the prime toric divisor D_j = sum_a Q_aj J_a restricted to Y
        is sum_a Q_aj tau_a with the charge matrix Q of `glsm`.
        **Arguments:**
        - `tloc (ArrayLike)`: A vector specifying a location in the Kahler cone, in the coordinates t^a dual to the rows
          of `glsm`.
        - `in_basis (bool)`: Whether to return the volumes of the divisors of the GLSM basis instead of those of all
          prime toric divisors. Defaults to `False`.
        **Raises:**
        - `ValueError`: Raised if `tloc` is not a vector of length N - dim X.
        **Returns:**
        - `np.ndarray`: The volumes of the N prime toric divisors, ordered as the rays, or of the N - dim X basis
          divisors, at the specified location.
        """
        tau_basis = self._volume_derivatives(tloc, 1)
        if in_basis:
            return tau_basis
        return self.glsm().T @ tau_basis

    def compute_curve_volumes(self, tloc: ArrayLike, only_extremal: bool = False) -> np.ndarray:
        """
        **Description:**
        Computes the volumes of the curves corresponding to the (not necessarily minimal) generators of the Mori cone
        `mori_cone` of the ambient toric phase, as `CalabiYau.compute_curve_volumes` of CYTools: a generator with
        coordinates c_a = C . J_a has the volume int_C J = sum_a c_a t^a.
        **Arguments:**
        - `tloc (ArrayLike)`: A vector specifying a location in the Kahler cone, in the coordinates t^a dual to the rows
          of `glsm`.
        - `only_extremal (bool)`: Whether to use only the extremal rays of the Mori cone. Defaults to `False`.
        **Returns:**
        - `np.ndarray`: The volumes of the curves, ordered as the rays (or extremal rays) of `mori_cone`.
        """
        c = self.mori_cone()
        if only_extremal:
            return c.extremal_rays().dot(tloc)
        return c.rays().dot(tloc)

    def compute_kappa_matrix(self, tloc: ArrayLike) -> np.ndarray:
        """
        **Description:**
        Computes the matrix kappa_{abc} t^c at a location in the Kahler cone, with the intersection numbers
        `intersection_numbers(in_glsm_basis=True)`, as `CalabiYau.compute_kappa_matrix` of CYTools. Only for threefolds.
        Also available as `compute_AA`.
        **Arguments:**
        - `tloc (ArrayLike)`: A vector specifying a location in the Kahler cone, in the coordinates t^a dual to the rows
          of `glsm`.
        **Raises:**
        - `NotImplementedError`: Raised if dim Y is not 3.
        - `ValueError`: Raised if `tloc` is not a vector of length N - dim X.
        **Returns:**
        - `np.ndarray`: The (N - dim X, N - dim X) matrix kappa_{abc} t^c at the specified location.
        """
        if self.dim() != 3:
            raise NotImplementedError("This function only supports Calabi-Yau 3-folds.")
        return self._volume_derivatives(tloc, 2)

    # aliases
    compute_AA = compute_kappa_matrix

    def compute_kappa_vector(self, tloc: ArrayLike) -> np.ndarray:
        """
        **Description:**
        Computes the vector kappa_{abc} t^b t^c at a location in the Kahler cone, as `CalabiYau.compute_kappa_vector`
        of CYTools, i.e. twice the basis divisor volumes of `compute_divisor_volumes`. Only for threefolds.
        **Arguments:**
        - `tloc (ArrayLike)`: A vector specifying a location in the Kahler cone, in the coordinates t^a dual to the rows
          of `glsm`.
        **Raises:**
        - `NotImplementedError`: Raised if dim Y is not 3.
        - `ValueError`: Raised if `tloc` is not a vector of length N - dim X.
        **Returns:**
        - `np.ndarray`: The vector kappa_{abc} t^b t^c at the specified location.
        """
        AA = self.compute_kappa_matrix(tloc)
        return AA.dot(tloc)

    def compute_inverse_kahler_metric(self, tloc: ArrayLike) -> np.ndarray:
        """
        **Description:**
        Computes the inverse Kahler metric at a location in the Kahler cone, as
        `CalabiYau.compute_inverse_kahler_metric` of CYTools: K^{ab} = 4 (tau_a tau_b - V kappa_{abc} t^c) with the
        volume V of `compute_cy_volume`, the basis divisor volumes tau_a of `compute_divisor_volumes` and the matrix of
        `compute_kappa_matrix`. This is the inverse of the metric d^2 K / dT_a d(conj T_b) of the Kahler potential
        K = -2 log V in the coordinates T_a = tau_a + i theta_a. Only for threefolds.
        **Arguments:**
        - `tloc (ArrayLike)`: A vector specifying a location in the Kahler cone, in the coordinates t^a dual to the rows
          of `glsm`.
        **Raises:**
        - `NotImplementedError`: Raised if dim Y is not 3.
        - `ValueError`: Raised if `tloc` is not a vector of length N - dim X.
        **Returns:**
        - `np.ndarray`: The (N - dim X, N - dim X) inverse Kahler metric at the specified location.
        """
        if self.dim() != 3:
            raise NotImplementedError("This function only supports Calabi-Yau 3-folds.")
        xvol = self.compute_cy_volume(tloc)
        Tau = self.compute_divisor_volumes(tloc, in_basis=True)
        AA = self.compute_AA(tloc)
        Kinv = 4 * (np.outer(Tau, Tau) - AA * xvol)
        return Kinv

    def compute_kahler_metric(self, tloc: ArrayLike) -> np.ndarray:
        """
        **Description:**
        Computes the Kahler metric at a location in the Kahler cone, the matrix inverse of
        `compute_inverse_kahler_metric`, as `CalabiYau.compute_kahler_metric` of CYTools. Only for threefolds. The
        inverse Kahler metric is singular, and has no inverse, if the basis divisors J_a do not restrict to linearly
        independent classes on Y (e.g. if a prime toric divisor does not meet Y, which `keep_all` allows).
        **Arguments:**
        - `tloc (ArrayLike)`: A vector specifying a location in the Kahler cone, in the coordinates t^a dual to the rows
          of `glsm`.
        **Raises:**
        - `NotImplementedError`: Raised if dim Y is not 3.
        - `ValueError`: Raised if `tloc` is not a vector of length N - dim X.
        - `np.linalg.LinAlgError`: Raised if the inverse Kahler metric is singular.
        **Returns:**
        - `np.ndarray`: The (N - dim X, N - dim X) Kahler metric at the specified location.
        """
        return np.linalg.inv(self.compute_inverse_kahler_metric(tloc))

    # Hodge numbers
    # -------------
    def e_polynomial(self, backend: str = "auto") -> np.ndarray:
        """
        **Description:**
        Hodge-Deligne polynomial E(Y;u,v) = sum_{p,q} e^{p,q} u^p v^q of the generic complete intersection Y, computed as
        in `COF.e_polynomial_generic_hypersurface` by summing over the torus orbits O(s) of the fan `fan`: on
        O(s) = (C*)^k the section of D^(i) restricts to a Laurent polynomial with Newton polytope the face F^(i)_s of the
        Newton polytope of D^(i) on which <m, v_j> = -a^(i)_j for all rays v_j of s. The sections with empty F^(i)_s
        vanish identically on O(s) and are dropped; if a remaining F^(i)_s is a point, Y misses O(s); if none remain,
        O(s) lies in Y and contributes (uv-1)^k. Otherwise Y ∩ O(s) is a nondegenerate complete intersection of t
        Laurent polynomials, whose E-polynomial follows from the Cayley trick: the hypersurface
        Y~ = {sum_i lambda_i f_i = 0} in (C*)^k x P^(t-1) fibres over (C*)^k with fibre P^(t-1) over Y ∩ O(s) and
        P^(t-2) elsewhere, so
            E(Y ∩ O(s)) = ( E(Y~) - (uv-1)^k [P^(t-2)] ) / (uv)^(t-1),
        and E(Y~) is the sum over the non-empty subsets I of the t polynomials of the E-polynomials of the nondegenerate
        hypersurfaces {sum_{i in I} lambda_i f_i = 0} in (C*)^k x (C*)^(|I|-1), whose Newton polytopes are the faces
        Cay(F^(i)_s : i in I) of the Cayley polytope of the Newton polytopes (`COF._face_e_polynomials`). For r = 1 this
        is exactly the hypersurface computation. The result is cached.
        **Arguments:**
        - `backend (str)`: How the h*-polynomials of the faces are obtained, "faces" (face by face, without enumerating
          dilations), "normaliz", "cytools" or "auto" ("faces" if PyNormaliz is installed, see `COF._resolve_backend`). Only used
          on the first call. Defaults to `"auto"`.
        **Raises:**
        - `ValueError`: Raised if a defining divisor has no global sections.
        **Returns:**
        - `np.ndarray`: e[p,q] for 0 <= p,q <= dim Y, as an object array of Python integers.
        """
        if self.__e_polynomial is None:
            backend = COF._resolve_backend(backend)
            fan = self.fan()
            piece, on_cay, face_e = _cayley_face_data(fan, self.__divisors, backend)
            n, r = self.__n, self.__r
            size = n + r + 1
            e = np.zeros((size, size), dtype=object)
            cones_by_dim = [np.zeros((1, 0), dtype=int)] + COF._cones_by_dimension(fan)
            for cones in cones_by_dim:
                k = n - cones.shape[1]
                masks = on_cay[cones].all(axis=1)
                for mask, count in zip(*np.unique(masks, axis=0, return_counts=True)):
                    e += int(count) * _stratum_e_polynomial(mask, k, piece, r, face_e, size)
            d = n - r
            if e[d + 1:, :].any() or e[:, d + 1:].any():
                raise RuntimeError(f"The E-polynomial has terms of degree > dim Y:\n{e}")
            self.__e_polynomial = e[:d + 1, :d + 1]
        return self.__e_polynomial.copy()

    def hodge_numbers_nonstringy(self, backend: str = "auto", check: bool = True) -> np.ndarray:
        """
        **Description:**
        Hodge diamond h[p,q] = h^{p,q}(Y) of the generic complete intersection, h^{p,q} = (-1)^(p+q) e^{p,q} from
        `e_polynomial`. This requires the cohomology of Y to be pure, i.e. Y compact with at most quotient
        singularities, which holds for a generic complete intersection of base-point-free (`is_nef`) divisors in the
        toric variety of a complete simplicial fan. This is the method of `COF.hodge_numbers_generic_hypersurface`
        extended to any codimension; the result is cached, so `backend` and `check` only matter on the first call.
        **Arguments:**
        - `backend (str)`: See `e_polynomial`. Defaults to `"auto"`.
        - `check (bool)`: Whether to verify that the fan is complete and that the Hodge numbers are non-negative and
          satisfy h^{p,q} = h^{q,p} and h^{p,q} = h^{d-p,d-q} (necessary for purity, not sufficient). Defaults to `True`.
        **Raises:**
        - `ValueError`: Raised (with `check`) if the fan is not complete or the E-polynomial is not that of a pure Hodge
          structure.
        **Returns:**
        - `np.ndarray`: The integer Hodge diamond, shape (dim Y + 1, dim Y + 1).
        """
        if self.__hodge_numbers_nonstringy is None:
            if check:
                COF._check_complete(self.fan())
            self.__hodge_numbers_nonstringy = COF._pure_hodge_numbers(self.e_polynomial(backend), check)
        return self.__hodge_numbers_nonstringy.copy()

    def hodge_numbers(self, backend: str = "auto") -> np.ndarray:
        """
        **Description:**
        Hodge diamond from the stringy E-function of the Cayley polytope of the Newton polytopes of the defining
        divisors (Batyrev-Borisov), as `FT_CY.F_Theory_Uplift.hodge_numbers_CY`: `COF.hodge_diamond_cy4` for a
        two-part nef partition in six dimensions and `COF.hodge_diamond_stringy` otherwise. This requires the Cayley
        polytope to be a reflexive Gorenstein support, e.g. the Newton polytopes to form a nef partition, and then gives
        the Hodge numbers of the (crepant resolution of the) complete intersection. No fan is needed. The result is
        cached. If the mirror complete intersection is known (`_link_mirror`) and its Hodge diamond has already been
        computed, the diamond is read off from it, h^{p,q}(Y) = h^{d-p,q}(mirror), after checking that the two Cayley
        cones are dual to each other.
        **Arguments:**
        - `backend (str)`: How the h*-polynomials of the faces of the Cayley polytope are obtained, "auto", "faces",
          "normaliz", "cytools" or "latte" (see `COF.hodge_diamond_stringy`): "faces" computes them face by face without
          enumerating dilations of the Cayley polytope, and is what "auto" uses if PyNormaliz is installed, except for
          a two-part nef partition in six dimensions, where "auto" uses the closed formulas of `COF.hodge_diamond_cy4`.
          Only used on the first call. Defaults to `"auto"`.
        **Raises:**
        - `ValueError`: Raised if the Cayley polytope is not a reflexive Gorenstein support.
        **Returns:**
        - `np.ndarray`: The integer Hodge diamond, shape (dim Y + 1, dim Y + 1).
        """
        if self.__hodge_numbers_stringy is None:
            self.__hodge_numbers_stringy = self.__hodge_numbers_from_mirror()
        if self.__hodge_numbers_stringy is None:
            # only the vertices of the Cayley polytope are needed, so it is not constructed as a `Polytope`
            vertices = self._cayley_vertices()
            diamond = COF.hodge_diamond_cy4 if (self.__n == 6 and self.__r == 2 and backend != "faces") else COF.hodge_diamond_stringy
            self.__hodge_numbers_stringy = diamond(vertices, backend)
        return self.__hodge_numbers_stringy.copy()

    def h11(self):
        return self.hodge_numbers()[1,1]

    def h21(self):
        return self.hodge_numbers()[2,1]

    def h12(self):
        return self.hodge_numbers()[1,2]

    def h22(self):
        return self.hodge_numbers()[2,2]

    def h31(self):
        return self.hodge_numbers()[3,1]

    def h13(self):
        return self.hodge_numbers()[3,1]

    def toric_kahler_cone(self):
        if self.__toric_kahler_cone is None:
            self.__toric_kahler_cone = self.mori_cone().dual()
        return self.__toric_kahler_cone

    def _link_mirror(self, mirror: CICY) -> None:
        """
        **Description:**
        Registers `mirror` as the mirror complete intersection of Y (the dual nef partition) and Y as the mirror of
        `mirror`, so that the stringy Hodge diamond is computed only once for the pair (see `hodge_numbers`). Nothing is
        assumed about `mirror` here: the duality of the two Cayley cones is checked before a diamond is taken over.
        **Arguments:**
        - `mirror (CICY)`: The mirror complete intersection.
        """
        self.__mirror = mirror
        mirror.__mirror = self

    def __hodge_numbers_from_mirror(self) -> np.ndarray | None:
        """
        **Description:**
        The stringy Hodge diamond of Y from that of the linked mirror, h^{p,q}(Y) = h^{d-p,q}(mirror), if the mirror
        has one cached and the vertices of the Cayley polytope of Y are exactly the primitive generators of the dual of
        the Cayley cone of the mirror (in the dual coordinates, with the natural pairing of M x Z^r and N x Z^r). The
        stringy E-function of `COF.hodge_diamond_stringy` is symmetric under exchanging a Gorenstein cone with its dual
        up to this reflection, so no further assumption enters.
        **Returns:**
        - `np.ndarray | None`: The Hodge diamond, or `None` if it cannot be taken from a mirror.
        """
        mirror = self.__mirror
        if mirror is None or mirror.__hodge_numbers_stringy is None:
            return None
        try:
            own = self._cayley_vertices()
            _, dual, _, _ = COF._hd_setup(mirror._cayley_vertices(), "cytools")
        except ValueError:
            return None
        if own.shape[1] != dual.shape[1] or set(map(tuple, own.tolist())) != set(map(tuple, dual.tolist())):
            return None
        return mirror.__hodge_numbers_stringy[::-1, :].copy()

    def Cayley_polytope(self) -> Polytope:
        if self.__Cayley_Polytope is None:
            self.__Cayley_Polytope = COF.cayley_polytope([P.vertices() for P in self.newton_polytopes()])
        return self.__Cayley_Polytope

    def _cayley_vertices(self) -> np.ndarray:
        """
        **Description:**
        The vertices of the Cayley polytope Cay = conv(Delta_1 x {e_1}, ..., Delta_r x {e_r}) of the Newton polytopes
        (`Cayley_polytope`), without constructing it as a `Polytope`, which enumerates all its lattice points. Every
        Delta_a x {e_a} is a face of Cay (on which the a-th of the last r coordinates takes its maximum 1), so the vertices
        of Cay are the vertices of the Delta_a (`newton_polytopes`) with e_a appended. If `Cayley_polytope` has already
        been constructed, its vertices are returned.
        **Returns:**
        - `np.ndarray`: The vertices, one per row: those of Delta_1, ..., Delta_r in turn (not in the order of
          `Cayley_polytope().vertices()`).
        """
        if self.__Cayley_Polytope is not None:
            return np.asarray(self.__Cayley_Polytope.vertices(), dtype=int)
        unit = np.eye(self.__r, dtype=int)
        vertex_sets = [np.asarray(P.vertices(), dtype=int).reshape(-1, self.__n) for P in self.newton_polytopes()]
        return np.vstack([np.column_stack([W, np.tile(unit[a], (len(W), 1))]) for a, W in enumerate(vertex_sets)])


def _integer_rows(A: ArrayLike, ncols: int, name: str) -> np.ndarray:
    """
    **Description:**
    Checks that `A` is a non-empty integer vector, or array of vectors (one per row), with `ncols` entries each, and
    returns it as a two-dimensional int64 array, as cygv reads its vector arguments (it converts them with `dtype=int`,
    which would silently truncate non-integer entries).
    **Arguments:**
    - `A (ArrayLike)`: The vector or vectors.
    - `ncols (int)`: The number of entries of each vector.
    - `name (str)`: The name of the argument, for the error message.
    **Raises:**
    - `ValueError`: Raised if `A` is empty, not numeric, not integral or of the wrong shape.
    **Returns:**
    - `np.ndarray`: The vectors, one per row, as an int64 array of shape (k, ncols).
    """
    A = np.asarray(A)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if (A.ndim != 2 or A.size == 0 or A.shape[1] != ncols or not np.issubdtype(A.dtype, np.number)
            or np.iscomplexobj(A) or not np.isfinite(A).all() or not np.array_equal(A, np.rint(A))):
        raise ValueError(f"`{name}` must be a non-empty integer array with {ncols} entries per row, got an array of "
                         f"shape {A.shape} and dtype {A.dtype}.")
    return np.rint(A).astype(np.int64)


def _cone_generators(hyperplanes: np.ndarray, dim: int) -> np.ndarray:
    """
    **Description:**
    Generators of the cone {x in R^dim : hyperplanes @ x >= 0} with ppl (`cytools.cone.dualize`): its extremal rays and
    both signs of a basis of its lineality space. Unlike `Cone(hyperplanes=...).rays()` it accepts (and drops) zero rows
    without warnings and returns a (0, dim) array for the zero cone.
    **Arguments:**
    - `hyperplanes (np.ndarray)`: Integer inward normals, one per row.
    - `dim (int)`: The ambient dimension.
    **Returns:**
    - `np.ndarray`: The generators, one per row, as an integer array of shape (k, dim).
    """
    M = np.asarray(hyperplanes, dtype=np.int64).reshape(-1, dim)
    return np.asarray(dualize(M[M.any(axis=1)]), dtype=np.int64).reshape(-1, dim)


def _partition_representatives(V: np.ndarray, divisors: np.ndarray, lattice_basis: np.ndarray) -> np.ndarray | None:
    """
    **Description:**
    Shifts divisors a^(1), ..., a^(r) with a^(1) + ... + a^(r) = (1, ..., 1) by principal divisors to a partition, i.e.
    representatives b^(i) = a^(i) + V m_i with coefficients 0 and 1 and b^(1) + ... + b^(r) = (1, ..., 1), if possible.
    A shift is determined by the values of b^(i) on dim X linearly independent rays, so each divisor has at most
    2^dim X representatives with coefficients 0 and 1 (as in `UF.divisor_in_zero_one_rep`); the rays need not form a
    lattice basis, since for a representative with integral shift m its values give back m exactly, and a rounded
    non-integral shift is only kept if it gives coefficients 0 and 1. Among them a combination
    with disjoint supports covering all rays is searched. The given divisors are tried first, so divisors that already
    form a partition are returned unchanged (as `UF.divisor_in_zero_one_rep` returns a divisor with coefficients 0 and 1
    unchanged), and otherwise those that already have coefficients 0 and 1 are kept whenever possible.
    **Arguments:**
    - `V (np.ndarray)`: The rays, one per row.
    - `divisors (np.ndarray)`: The divisor coefficient vectors, one per row, summing to (1, ..., 1).
    - `lattice_basis (np.ndarray)`: Zero-based indices of dim X linearly independent rays.
    **Returns:**
    - `np.ndarray | None`: The (r, N) array of partition representatives, or `None` if there is none.
    """
    n = V.shape[1]
    inverse = np.linalg.inv(V[lattice_basis].astype(float))
    candidates = []
    for a in divisors:
        representatives = []
        for values in product((0, 1), repeat=n):
            m = np.rint(inverse @ (np.array(values) - a[lattice_basis])).astype(int)
            b = a + V @ m
            if np.all((b == 0) | (b == 1)):
                representatives.append(b)
        if not representatives:
            return None
        # the given divisor first (if it has coefficients 0 and 1), so that a given partition is returned unchanged
        representatives.sort(key=lambda b: not np.array_equal(b, a))
        candidates.append(representatives)

    def search(i: int, total: np.ndarray) -> list[np.ndarray] | None:
        if i == len(candidates):
            return [] if np.all(total == 1) else None
        for b in candidates[i]:
            if np.all(total + b <= 1):
                rest = search(i + 1, total + b)
                if rest is not None:
                    return [b] + rest
        return None

    solution = search(0, np.zeros(V.shape[0], dtype=int))
    return None if solution is None else np.array(solution, dtype=int)


def _cayley_face_data(fan: Fan, divisors: np.ndarray, backend: str) -> tuple[np.ndarray, np.ndarray, dict[frozenset[int], tuple[int, np.ndarray]]]:
    """
    **Description:**
    The Cayley polytope Cay = conv(Delta_1 x {e_1}, ..., Delta_r x {e_r}) of the Newton polytopes Delta_i of the
    divisors, the ray-vertex incidences of its vertices and the E-polynomials of the nondegenerate torus hypersurfaces
    of all its faces (`COF._face_e_polynomials`), keyed by the vertex sets of the faces. The vertices of Cay are the
    vertices of the Delta_i, and for a cone s the vertices of Cay on the face Cay(F^(i)_s : i in I) are the vertices of
    the Delta_i, i in I, that lie on F^(i)_s.
    **Arguments:**
    - `fan (Fan)`: The fan; its rays are `fan.vectors()`.
    - `divisors (np.ndarray)`: The divisor coefficient vectors, one per row.
    - `backend (str)`: "faces", "normaliz" or "cytools".
    **Raises:**
    - `ValueError`: Raised if a divisor has no global sections.
    **Returns:**
    - `tuple[np.ndarray, np.ndarray, dict]`: `(piece, on_cay, face_e)`: piece[v] = i for the vertices v of Cay coming
      from Delta_i, on_cay[j, v] = (vertex v lies on the face of Delta_i selected by ray j), and the per-face
      E-polynomials.
    """
    vertex_sets, incidences = [], []
    for a in divisors:
        _, W, on_face = COF._newton_polytope_incidence(fan, a)
        vertex_sets.append(W)
        incidences.append(on_face)
    r = len(vertex_sets)
    E = np.eye(r, dtype=int)
    W_cay = np.vstack([np.column_stack([W, np.tile(E[i], (len(W), 1))]) for i, W in enumerate(vertex_sets)])
    piece = np.concatenate([np.full(len(W), i, dtype=int) for i, W in enumerate(vertex_sets)])
    on_cay = np.concatenate(incidences, axis=1)
    return piece, on_cay, COF._face_e_polynomials(W_cay, backend)


def _stratum_e_polynomial(mask: np.ndarray, k: int, piece: np.ndarray, r: int, face_e: dict[frozenset[int], tuple[int, np.ndarray]], size: int) -> np.ndarray:
    """
    **Description:**
    E-polynomial of Y ∩ O(s) for a torus orbit O(s) of dimension k, see `CICY.e_polynomial`: with the Cayley vertices
    on the faces F^(i)_s given by `mask`, the sections with empty face are dropped, a point face gives 0, no remaining
    section gives (uv-1)^k, and otherwise the Cayley trick is applied to the t remaining sections.
    **Arguments:**
    - `mask (np.ndarray)`: Boolean array over the vertices of the Cayley polytope, True for the vertices on the faces
      F^(i)_s.
    - `k (int)`: The dimension of the orbit.
    - `piece (np.ndarray)`: piece[v] = i for the vertices v coming from Delta_i.
    - `r (int)`: The number of divisors.
    - `face_e (dict)`: The per-face E-polynomials of the Cayley polytope, see `_cayley_face_data`.
    - `size (int)`: The size of the coefficient arrays.
    **Raises:**
    - `RuntimeError`: Raised if a required face of the Cayley polytope is missing or the division by (uv)^(t-1) fails.
    **Returns:**
    - `np.ndarray`: The (size, size) coefficient array of E(Y ∩ O(s)).
    """
    zero = np.zeros((size, size), dtype=object)
    counts = np.bincount(piece[mask], minlength=r)
    alive = np.flatnonzero(counts).tolist()
    if not alive:
        return COF._uv_minus_one_power(k, size)
    if (counts[alive] == 1).any():
        return zero
    t = len(alive)
    e = zero.copy()
    for s in range(1, t + 1):
        for I in combinations(alive, s):
            key = frozenset(np.flatnonzero(mask & np.isin(piece, I)).tolist())
            if key not in face_e:
                raise RuntimeError(f"The vertex set {sorted(key)} is not a face of the Cayley polytope.")
            dim_G, E_G = face_e[key]
            torus_dim = k + s - 1
            if dim_G > torus_dim:
                raise RuntimeError(f"A face of dimension {dim_G} in a torus of dimension {torus_dim}.")
            padded = zero.copy()
            padded[:E_G.shape[0], :E_G.shape[1]] = E_G
            e += COF._poly_mul(padded, COF._uv_minus_one_power(torus_dim - dim_G, size))
    projective = zero.copy()
    for j in range(t - 1):
        projective[j, j] = 1
    e -= COF._poly_mul(COF._uv_minus_one_power(k, size), projective)
    shift = t - 1
    if shift:
        if e[:shift, :].any() or e[:, :shift].any():
            raise RuntimeError(f"The Cayley-trick E-polynomial is not divisible by (uv)^{shift}:\n{e}")
        divided = zero.copy()
        divided[:size - shift, :size - shift] = e[shift:, shift:]
        e = divided
    return e

    