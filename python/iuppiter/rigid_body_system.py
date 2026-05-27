"""
kinematic_soa.py  --  SoA O(n) Rigid Body Kinematics   [v3]
=============================================================
 
Algorithm  : Featherstone RBDA (position + velocity FK)
Complexity : O(n_bodies) traversal | O(n_atoms) atom scatter (vectorized)
Layout     : Structure-of-Arrays -- flat numpy arrays, zero per-body objects
Joints     : Weld | Pin | Prismatic | Free  (int enum, no vtable)
H-matrix   : motion subspace, computed procedurally from (joint_type, axis)
Traversal  : BFS topological sort, computed once at finalize()
Visualizer : pyvista (preferred) or matplotlib fallback
 
------------------------------------------------------------------------------
JAIN vs FEATHERSTONE -- May 2026
------------------------------------------------------------------------------
Both are O(n) and equivalent in complexity.
 
Jain's Spatial Operator Algebra (JPL 1991, book 2011) frames everything as
tip-to-base operator products (phi operators, inertia operators, factored
Newton-Euler).  Elegant for deriving new algorithms and proving correctness.
 
Featherstone's RBDA notation maps more directly to SIMD/GPU code.  Pinocchio 3
(LAAS-CNRS, de-facto reference in 2026), Drake, and MuJoCo all use Featherstone
recursion internally.
 
For 100k rigid bodies / 1M atoms:
  Bodies are likely many INDEPENDENT small trees (CG molecules), not one
  100k-DOF serial chain.  The serial O(n) recursion per tree is trivially fast;
  the bottleneck is throughput across trees -- batched FK.
  cuRobo (NVIDIA 2023+) and Isaac Lab batch FK/dynamics across GPU threads.
  On CPU: numba.prange across trees, serial O(n) within each tree.
 
Verdict: Featherstone for implementation, Jain for reasoning about the
Jacobian-transpose force projection Q = J^T F.
 
------------------------------------------------------------------------------
SIMBODY COMPARISON (MatterSubsystem)
------------------------------------------------------------------------------
Simbody models:
    qdot = N u                       kinematic differential equations
    M udot + G^T mult = f            equations of motion
    G udot = b                       constraint equations
 
What Simbody has that we DO NOT (and why):
 
  N matrix (qdot = N u):
    For PIN and PRISMATIC joints, N = I so qdot = u directly.
    For quaternion FREE joints, N is 4x3.  We currently assume N = I,
    which is wrong for proper quaternion integration of free bodies.
    Flag: FREE joint q should eventually be a 7-vector (quaternion + xyz).
 
  Constraint subsystem G = [P; V; A]:
    Holonomic (position), non-holonomic (velocity), acceleration constraints.
    We have no constraints -- not needed for our MD use case.
 
  System Jacobian J (partial velocity matrix, explicit):
    We compute J^T F implicitly via the Phi tip-to-base pass instead.
 
  Composite body inertia R_i:
    Tip-to-base sum assuming all joints below are locked.
    Needed for recursive Newton-Euler (inverse dynamics).
    NOT needed for ABA (forward dynamics) -- we skip it.
 
  Articulated body inertia I_A[i]:
    Tip-to-base pass of ABA; accounts for joint compliance.
    Needed for O(n) forward dynamics.  Stubbed here.
 
  Quaternion normalization constraints n(q):
    Needed when FREE joints use quaternions.  Not yet implemented.
 
What Simbody has that we DO have (equivalent):
  - Tree topology (parent array, BFS topological order)
  - Position FK: X_GB via base-to-tip transform accumulation
  - Velocity FK: V_GB via Phi^T base-to-tip recursion (this file)
  - Phi matrix concept (computed inline from body origins)
  - Per-body mass
  - Joint types and H-matrix
 
What we have that Simbody does not:
  - SoA layout (Simbody is AoS + PIMPL)
  - Atom stations and O(n_atoms) scatter
  - Direct OpenMM force pipeline hooks
 
------------------------------------------------------------------------------
REALIZE STAGES -- what they are and whether we need them
------------------------------------------------------------------------------
Simbody stages and our equivalents:
 
  realizeInstance     : allocation / one-time setup
                        -> our __init__ + finalize()
                        STATUS: done.
 
  realizePosition     : q -> X_GB, Phi, COM_G, Mk_G
                        -> our forward_kinematics()
                        STATUS: done (X_GB + atom scatter).
                        Phi helpers: _phi6(), _skew3()  (done).
                        Mk_G spatial inertia: _compute_spatial_inertia()  (done).
 
  realizeVelocity     : (q, u) -> V_GB, coriolis a[i], gyroscopic b[i]
                        -> our realize_velocity()
                        STATUS: V_GB implemented.
                        Coriolis c_bias: computed in realize_velocity  (done).
                        Gyroscopic pA: computed in _realize_articulated_body_inertia  (done).
                        NEEDED FOR: kinetic energy, integrator, ABA bias.
 
  realizeDynamics     : articulated body inertia pass (tip -> base, ABA Pass 2)
                        -> our _realize_articulated_body_inertia()  (done).
                        NEEDED FOR: O(n) forward dynamics.
 
  realizeAcceleration : ABA Pass 3 (base -> tip), computes udot and A_GB
                        -> our _realize_acceleration()  (done).
                        NEEDED FOR: forward dynamics.
 
  Composite body inertia (separate from ABA):
                        Tip-to-base sum of locked-joint inertias.
                        Needed for Newton-Euler inverse dynamics.
                        NOT needed for our ABA + OpenMM path -- skipped.
 
  Priority order for future implementation:
    1. realize_velocity: done here.
    2. ABA pass 2 + 3: when adding an integrator.
    3. N matrix fix for FREE joints: when quaternion integration matters.
    4. Full Mk_G: when kinetic energy or gyroscopic forces are needed.
"""
 
# ---- imports -----------------------------------------------------------------
import sys
import time
import argparse
import numpy as np
from enum import IntEnum
import numpy as np
from collections import defaultdict, deque
from typing import Optional, List
import parmed as pmd
from numba import njit, prange
import numba as nb
import pyvista as pv
 
 
# ==============================================================================
# TRANSFORM NOTATION
# ==============================================================================
#
# Convention: X_AB is the pose of frame B expressed in frame A.
#   It converts coordinates FROM frame B TO frame A:
#       p_A = X_AB * p_B
#
# A 4x4 homogeneous transform is stored as:
#   X_AB = [ R_AB  t_AB ]
#           [  0     1  ]
#
#   R_AB (3x3 rotation):
#       Columns are the B-frame unit axes expressed in A coordinates.
#       Example: R_GB[:,0] = body X-axis direction expressed in world space.
#       If you have a vector v_body in body coordinates,
#       then v_world = R_GB @ v_body.
#
#   t_AB (3x1 translation):
#       Position of B's origin expressed in A coordinates.
#       Example: t_GB = where the body origin sits in world space.
#
# Full transform:
#   p_world = R_GB @ p_body + t_GB
#   (this is exactly what the atom scatter einsum computes)
#
# How we store it:
#   X_world[i]          = X_GB for body i, shape (4,4)
#   X_world[i, :3, :3]  = R_GB  (rotation)
#   X_world[i, :3,  3]  = t_GB  (translation, body origin in world)
#
# ------------------------------------------------------------------------------
# FRAME NAMES (following Simbody convention, simplified)
# ------------------------------------------------------------------------------
#
#   G = Ground  (world frame, inertial, fixed to the simulation box)
#   P = Parent body frame
#   B = Body (child) frame
#   F = Parent joint frame -- fixed to P, offset to where the joint lives on P
#   M = Child joint frame  -- fixed to B, offset to where the joint lives on B
#
# Full Simbody chain:
#   G -> P -> F -> [joint DOF] -> M -> B
#   X_PB = X_PF * X_FM(q) * X_MB    (three frames, one moving piece X_FM)
#
# What we do (COLLAPSED):
#   G -> P -> [joint DOF] -> B
#   T_local  = joint_transform(q) @ X_ref
#   X_world[i] = X_world[parent] @ T_local
#   where X_ref ~ X_PF * X_MB  (the two fixed offsets merged into one)
#
# Consequence of collapsing: we cannot separately recover the joint frame
# positions (F and M).  Fine for atom scatter and force projection.
# If joint-frame Jacobians are needed later, split X_ref into X_PF + X_MB.
#
# ------------------------------------------------------------------------------
# PHI MATRIX (shift operator)
# ------------------------------------------------------------------------------
#
#   Phi(r) = [ I   0 ]   (6x6 spatial matrix)
#             [ r*  I ]
#   where r* = skew(r) = cross-product matrix of the 3-vector r.
#   r = t_world[child] - t_world[parent]  (in Ground frame)
#
#   Phi^T shifts spatial velocities OUTWARD (parent -> child):
#       V_child = Phi^T * V_parent + H * u
#
#   Phi   shifts spatial forces   INWARD  (child -> parent):
#       F_parent += Phi * F_child
#
#   We compute Phi inline (no explicit 6x6 storage needed).
# ==============================================================================
 
 
# ==============================================================================
# JOINT MODEL
#
# Spatial vector layout: [omega_x, omega_y, omega_z, v_x, v_y, v_z]
#   Indices [0:3] = angular (rotation) part
#   Indices [3:6] = linear  (velocity) part
#   (Featherstone section 2.2 convention)
#
# H-matrix (Featherstone calls it S; Jain calls it H-hat):  shape (6, nDOF)
#   Encodes which spatial DOFs the joint leaves free.
#   Spatial velocity recursion:
#       V_GB[child] = Phi^T(r) * V_GB[parent] + H * u
# ==============================================================================
 
class JointType(IntEnum):
    WELD      = 0   # 0 DOF -- rigid weld, no motion allowed
    PIN       = 1   # 1 DOF -- revolute: rotation about a fixed axis
    PRISMATIC = 2   # 1 DOF -- prismatic: translation along a fixed axis
    FREE      = 3   # 6 DOF -- unconstrained floating body
                    # CAUTION: q is a scalar (rotation angle) in this prototype.
                    # Production use requires q as 7-vector (unit quaternion + xyz).
 
JOINT_DOF = np.array([0, 1, 1, 6], dtype=np.int32) 
 
# ---- ABA debug guards + SHAKE tuning constants --------------------------------
#
# _ABA_DEBUG  : set False in production or when profiling large molecules.
#               The checks mirror C++ ``#ifdef NDEBUG`` guards.
# _SHAKE_*    : SHAKE / RATTLE numerical safety constants.
#

_ABA_DEBUG: bool = True

_SHAKE_DEGEN_TOL: float = 1e-10  # skip SHAKE constraint if G_sq < this
_SHAKE_MAX_STEP:  float = 0.5    # Angstrom  -- max position correction per step
_SHAKE_MAX_MU:    float = 10.0   # nm/ps     -- max velocity correction per RATTLE step


def _assert_finite(arr: np.ndarray, name: str,
                   context: str = "",
                   body_idx: Optional[int] = None) -> None:
    """
    Defensive guard: raise ``RuntimeError`` if *arr* contains any NaN or Inf.

    Disabled globally when ``_ABA_DEBUG is False``.

    Parameters
    ----------
    arr      : ndarray to test (any shape)
    name     : human-readable label used in the error message
    context  : function / stage name for quick location of the fault
    body_idx : body index to include when the check is per-body

    Notes
    -----
    In the future C++ port these become ``assert``s compiled out by
    ``-DNDEBUG``.  Keeping the same pattern here makes the port direct.
    """
    if not _ABA_DEBUG:
        return
    if np.isfinite(arr).all():
        return
    n_bad   = int((~np.isfinite(arr)).sum())
    flat    = arr.ravel()
    fi      = int(np.argmax(~np.isfinite(flat)))
    val     = float(flat[fi])
    body_s  = f" (body {body_idx})" if body_idx is not None else ""
    ctx_s   = f" [{context}]"       if context               else ""
    raise RuntimeError(
        f"Non-finite value detected{ctx_s}{body_s}: "
        f"\'{name}\' has {n_bad} NaN/Inf entries "
        f"(first at flat index {fi} = {val:g}).\n"
        f"  Array shape: {arr.shape}  dtype: {arr.dtype}\n"
        f"  Tip: set _ABA_DEBUG=True and reproduce with a small test molecule "
        f"to narrow down the source."
    )


# ---- spatial math ------------------------------------------------------------
 
def _rodrigues(axis: np.ndarray, theta: float) -> np.ndarray:
    """
    3x3 rotation matrix via Rodrigues formula.
    axis need not be unit-length (normalized internally).
    """
    n = axis / (np.linalg.norm(axis) + 1e-15)
    K = np.array([[0, -n[2], n[1]],
                  [n[2],  0, -n[0]],
                  [-n[1], n[0],  0]], dtype=np.float64)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
 
 
def _T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Assemble a 4x4 homogeneous transform from 3x3 rotation R and 3-vector p."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = p
    return T
 
 
def _Ttrans(p: np.ndarray) -> np.ndarray:
    """Pure-translation 4x4 homogeneous transform (rotation = identity)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = p
    return T


def _skew3(v: np.ndarray) -> np.ndarray:
    """3x3 skew-symmetric (cross-product) matrix of a 3-vector."""
    return np.array([[ 0.0,  -v[2],  v[1]],
                     [ v[2],  0.0,  -v[0]],
                     [-v[1],  v[0],   0.0]], dtype=np.float64)


def _phi6(r: np.ndarray) -> np.ndarray:
    """
    6x6 inward force-shift matrix Phi(r): F_parent = Phi(r) @ F_child.
    r = t_GB[child] - t_GB[parent]  (in Ground frame)

    Phi(r) = [ I    r× ]
              [ 0    I  ]

    Its transpose Phi(r)^T = [[I, 0], [-r×, I]] shifts spatial velocities
    outward: V_child = Phi(r)^T @ V_parent + H*u  (same as realize_velocity).
    """
    rx = _skew3(r)
    P  = np.eye(6, dtype=np.float64)
    P[:3, 3:] = rx
    return P


def _spatial_vel_cross(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Spatial velocity cross product  v × w  (Featherstone crm(v)*w).
    v = [omega; v_lin],  w = [w_ang; w_lin]
    result = [omega × w_ang;  v_lin × w_ang + omega × w_lin]
    Used to compute coriolis bias: c_bias[i] = V_GB[i] × (H[i]*u[i]).
    """
    omega, vl   = v[:3], v[3:]
    w_ang, w_lin = w[:3], w[3:]
    return np.concatenate([
        np.cross(omega, w_ang),
        np.cross(vl,    w_ang) + np.cross(omega, w_lin),
    ])


def _spatial_force_cross(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """
    Spatial force cross product  v ×* f  (Featherstone crf(v)*f).
    v = [omega; v_lin],  f = [f_ang; f_lin]
    result = [omega × f_ang + v_lin × f_lin;  omega × f_lin]
    Used to build gyroscopic bias: pA[i] = V_GB[i] ×* (Mk_G[i] @ V_GB[i]).
    """
    omega, vl   = v[:3], v[3:]
    f_ang, f_lin = f[:3], f[3:]
    return np.concatenate([
        np.cross(omega, f_ang) + np.cross(vl, f_lin),
        np.cross(omega, f_lin),
    ])
 
 
def joint_transform(jtype: int, axis: np.ndarray, q: float) -> np.ndarray:
    """
    Compute T_joint(q): the 4x4 SE(3) transform contributed by the joint DOF.
 
    This corresponds to X_FM(q) in Simbody notation -- the moving piece that
    the generalized coordinate q drives.
 
    The full local transform is:
        T_local = joint_transform(q) @ X_ref
    where X_ref is the constant parent->body offset at q=0 (our collapsed X_PF*X_MB).
 
    Then:
        X_world[child] = X_world[parent] @ T_local
 
    PIN:       rotates about `axis` by angle q (Rodrigues formula)
    PRISMATIC: translates along `axis` by distance q
    FREE:      rotates about `axis` by angle q (simplified -- see class note)
    WELD:      identity (no DOF, no motion)
    """
    if jtype == JointType.WELD:
        return np.eye(4, dtype=np.float64)
    elif jtype == JointType.PIN:
        return _T(_rodrigues(axis, q), np.zeros(3))
    elif jtype == JointType.PRISMATIC:
        ax = axis / (np.linalg.norm(axis) + 1e-15)
        return _Ttrans(ax * q)
    elif jtype == JointType.FREE:
        return _T(_rodrigues(axis, q), np.zeros(3))
    return np.eye(4, dtype=np.float64)
 
 
def H_matrix(jtype: int, axis: np.ndarray) -> np.ndarray:
    """
    Motion subspace H: shape (6, nDOF).
 
    Encodes which spatial DOFs the joint leaves free.
    Featherstone calls this S; Jain calls it H-hat.
 
    Spatial velocity recursion:
        V_GB[child] = Phi^T(r) * V_GB[parent] + H * u
 
    Layout of H:
        Rows [0:3] correspond to angular (omega) spatial DOFs.
        Rows [3:6] correspond to linear (v) spatial DOFs.
 
    PIN (revolute about axis):
        H[:,0] = [ax, 0, 0, 0]  -- only the angular rows are non-zero.
        Meaning: the joint contributes angular velocity but no linear velocity
        at the joint frame origin.
 
    PRISMATIC (translate along axis):
        H[:,0] = [0, 0, 0, ax]  -- only the linear rows are non-zero.
 
    WELD:
        H is (6, 0) -- zero columns, no free DOF.
 
    FREE:
        H = I_6  -- all 6 DOFs free.
        (Simplified because q is scalar here; production needs H columns
        corresponding to the quaternion parametrization.)
    """
    ax = axis / (np.linalg.norm(axis) + 1e-15)
    if jtype == JointType.WELD:
        return np.zeros((6, 0), dtype=np.float64)
    elif jtype == JointType.PIN:
        H = np.zeros((6, 1), dtype=np.float64)
        H[:3, 0] = ax           # angular rows = axis
        return H
    elif jtype == JointType.PRISMATIC:
        H = np.zeros((6, 1), dtype=np.float64)
        H[3:, 0] = ax           # linear rows = axis
        return H
    elif jtype == JointType.FREE:
        # PROTOTYPE SIMPLIFICATION: q and u are scalars (rotation about axis).
        # H is therefore (6,1) selecting that angular DOF -- same structure as PIN.
        # Production: q = 7-vector (quaternion + xyz), H = I_6, u = 6D spatial vel.
        H = np.zeros((6, 1), dtype=np.float64)
        H[:3, 0] = ax
        return H
    return np.zeros((6, 0), dtype=np.float64)
 
 
# ==============================================================================
# RigidBodySystem -- pure SoA, no per-body heap objects
#
# Body arrays, indexed [0 .. n_bodies):
#   parent         int32  (N,)      index of parent body; -1 = root (child of Ground)
#   jtype          int32  (N,)      JointType enum value
#   jaxis          f64    (N,3)     joint axis in parent frame
#   X_ref          f64    (N,4,4)   constant parent->body offset at q=0 (X_PF*X_MB)
#   q              f64    (N,)      generalized position  (1 scalar per body in prototype)
#   u              f64    (N,)      generalized velocity  (1 scalar per body in prototype)
#   mass           f64    (N,)
#
# Computed by forward_kinematics (realize_position):
#   X_world        f64    (N,4,4)   X_GB: body frame pose in Ground
#                                   X_world[i,:3,:3] = R_GB (rotation)
#                                   X_world[i,:3, 3] = t_GB (origin in world)
#
# Computed by realize_velocity:
#   V_GB           f64    (N,6)     spatial velocity [omega_x,y,z, v_x,y,z] in Ground
#
# Atom arrays, indexed [0 .. n_atoms):
#   ab             int32  (A,)      atom -> body index
#   station        f64    (A,3)     atom position in body frame ("atom station")
#   amass          f64    (A,)
#   element        int32  (A,)      atomic number
#
# Computed by forward_kinematics (atom scatter):
#   pos_world      f64    (A,3)     atom position in Ground frame
#
# Force pipeline (filled externally, consumed by project_forces_to_generalized):
#   F_atom_world   f64    (A,3)     per-atom force in Ground frame (from OpenMM)
#   F_body_spatial f64    (N,6)     [torque; force] per body, Ground frame
#   Q              f64    (N,)      generalized force per joint DOF (J^T F)
# ==============================================================================
 
class RigidBodySystem:
    """
    Structure-of-Arrays rigid body / atom system.
 
    Usage:
        rbs = RigidBodySystem()
        b0 = rbs.add_body("base",   parent_id=-1, joint=JointType.WELD, ...)
        b1 = rbs.add_body("link_1", parent_id=b0, joint=JointType.PIN,  ...)
        rbs.add_atoms(b1, stations=np.random.randn(20, 3))
        rbs.finalize()
 
        # Each MD step:
        rbs.forward_kinematics()       # q -> X_world, pos_world
        rbs.realize_velocity()         # u -> V_GB
        mock_openmm_forces(rbs)        # placeholder for OpenMM call
        scatter_atom_forces(rbs)       # F_atom_world -> F_body_spatial
        project_forces_to_generalized(rbs)  # F_body_spatial -> Q
        rbs._realize_articulated_body_inertia()  # ABA pass 2
        rbs._realize_acceleration()              # ABA pass 3 -> udot
    """
 
    def __init__(self, max_bodies: int = 200_000, max_atoms: int = 2_000_000):
        N = max_bodies
        A = max_atoms
 
        # -- Body SoA ----------------------------------------------------------
        self.n_bodies  = 0
        self.parent    = np.full(N, -1, dtype=np.int32)
        self.jtype     = np.zeros(N, dtype=np.int32)
        self.jaxis     = np.zeros((N, 3), dtype=np.float64)
        self.X_ref     = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
        self.q         = np.zeros(N, dtype=np.float64)
        self.u         = np.zeros(N, dtype=np.float64)
        self.mass      = np.ones(N, dtype=np.float64)
        self.bname     = np.empty(N, dtype=object)
        self.bname[:]  = ''
 
        # root_welded: if True, root bodies (parent == -1) are fixed to Ground.
        # If False, the root's joint DOF is live (floating base).
        self.root_welded: bool = True
 
        # -- Computed by forward_kinematics (realize_position) -----------------
        # X_world[i] = X_GB for body i.
        # X_world[i, :3, :3] = R_GB: rotation matrix, columns = body axes in world.
        # X_world[i, :3,  3] = t_GB: body origin position in world.
        self.X_world   = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
 
        # -- Computed by realize_velocity --------------------------------------
        # V_GB[i] = 6D spatial velocity of body i in Ground frame.
        # V_GB[i, 0:3] = omega: angular velocity of the body, in Ground
        # V_GB[i, 3:6] = v:     linear velocity of the body ORIGIN, in Ground
        self.V_GB      = np.zeros((N, 6), dtype=np.float64)
 
        # -- Atom SoA ----------------------------------------------------------
        self.n_atoms   = 0
        self.ab        = np.zeros(A, dtype=np.int32)          # atom -> body
        self.station   = np.zeros((A, 3), dtype=np.float64)   # pos in body frame
        self.amass     = np.ones(A, dtype=np.float64)
        self.element   = np.full(A, 6, dtype=np.int32)        # atomic number
 
        # -- Computed by forward_kinematics (atom scatter) ---------------------
        # pos_world[j] = R_GB[body[j]] @ station[j] + t_GB[body[j]]
        self.pos_world = np.zeros((A, 3), dtype=np.float64)
 
        # -- Force pipeline ----------------------------------------------------
        # F_atom_world: per-atom force in Ground frame, written by OpenMM (or mock).
        self.F_atom_world   = np.zeros((A, 3), dtype=np.float64)
        # F_body_spatial: accumulated per-body spatial force.
        #   [:, 0:3] = torque about body origin, in Ground
        #   [:, 3:6] = total force on body, in Ground
        self.F_body_spatial = np.zeros((N, 6), dtype=np.float64)
        # Q: generalized force per joint DOF.  Result of J^T F.
        # Feeds into ABA Pass 2 as the applied tau[i].
        self.Q              = np.zeros(N, dtype=np.float64)
 
        # udot: generalized acceleration.  Set by ABA pass 3.
        self.udot           = np.zeros(N, dtype=np.float64)

        # -- Spatial inertia (computed by forward_kinematics) ------------------
        # Mk_G[i]: 6x6 spatial inertia of body i in Ground frame.
        # Assembled from atom point masses:
        #   upper-left  = sum_j m_j*(|c_j|^2 I - c_j c_j^T)
        #   upper-right = sum_j m_j * skew(c_j)
        #   lower-left  = -upper-right
        #   lower-right = sum_j m_j * I
        # where c_j = pos_world[j] - t_GB[i]  (atom station in Ground frame).
        self.Mk_G           = np.zeros((N, 6, 6), dtype=np.float64)

        # -- Coriolis bias acceleration (computed by realize_velocity) ---------
        # c_bias[i] = V_GB[i] × (H[i]*u[i])  (spatial velocity cross product).
        # Enters ABA Pass 2 as the per-body coriolis/centripetal bias term.
        self.c_bias         = np.zeros((N, 6),    dtype=np.float64)

        # -- ABA working arrays (Pass 2: tip→base; Pass 3: base→tip) ----------
        self._aba_I_A   = np.zeros((N, 6, 6), dtype=np.float64)  # articulated body inertia
        self._aba_pA    = np.zeros((N, 6),    dtype=np.float64)  # gyroscopic bias force
        self._aba_U     = np.zeros((N, 6),    dtype=np.float64)  # I_A @ H  (1-DOF: 6-vector)
        self._aba_d     = np.zeros(N,         dtype=np.float64)  # H^T I_A H (scalar)
        self._aba_u_bar = np.zeros(N,         dtype=np.float64)  # tau - H^T pA

        # -- Spatial acceleration per body (Pass 3 output) --------------------
        self.A_GB           = np.zeros((N, 6),    dtype=np.float64)
 
        # Atom metadata: joint-boundary flags.
        # inboard atom  -- the atom in this body bonded to the PARENT body
        #                  (the cut bond on the "incoming" side of the joint).
        # outboard atom -- the atom in this body bonded to a CHILD body
        #                  (the cut bond on the "outgoing" side).
        # A CA atom in an alpha body is BOTH: inboard (from phi cut N-CA)
        # and outboard (from psi cut CA-C).
        self.atom_is_inboard  = np.zeros(A, dtype=np.bool_)
        self.atom_is_outboard = np.zeros(A, dtype=np.bool_)
 
        # Bond list for visualization.  Populated by build_from_prmtop_rst7.
        # bond_i / bond_j: RBS atom indices (not original prmtop indices).
        # bond_same_body:  True  -> both endpoints in same rigid body (white)
        #                  False, bond_is_loop=False -> orange (phi/psi joint bonds)
        #                  False, bond_is_loop=True  -> magenta (loop closure bonds)
        B                 = A          # upper bound: bonds <= atoms for most molecules
        self.n_bonds       = 0
        self.bond_i        = np.zeros(B, dtype=np.int32)
        self.bond_j        = np.zeros(B, dtype=np.int32)
        self.bond_same_body = np.zeros(B, dtype=np.bool_)
        self.bond_is_loop   = np.zeros(B, dtype=np.bool_)   # loop closure bonds
 
        # Holonomic constraints (loop closure bonds become distance constraints).
        # Populated by build_from_prmtop_rst7 when cycles are detected.
        #
        # Scientific background:
        # When the molecular bond graph has cycles (e.g., disulfide bridges,
        # metal coordination), we build a spanning tree of the bond graph.
        # Tree edges become rigid connections (contributing to union-find bodies).
        # Non-tree edges (loop closure bonds, Simbody's "loop constraints") become
        # holonomic constraints: p_k(q) = |pos_i(q) - pos_j(q)| - d0 = 0.
        # These are enforced iteratively by SHAKE in generalized coordinates
        # (see enforce_constraints below).
        #
        # SoA layout (all arrays length MAX_CON):
        #   con_ri  : RBS atom index of first atom
        #   con_rj  : RBS atom index of second atom
        #   con_d0  : target distance (Angstrom at rst7 reference config)
        MAX_CON          = 50_000
        self.n_constraints = 0
        self.con_ri      = np.zeros(MAX_CON, dtype=np.int32)
        self.con_rj      = np.zeros(MAX_CON, dtype=np.int32)
        self.con_d0      = np.zeros(MAX_CON, dtype=np.float64)
 
        # -- Internal ----------------------------------------------------------
        self._topo     = np.zeros(N, dtype=np.int32)
        self._ready    = False
 
    # ---- builder API ---------------------------------------------------------
 
    def add_body(
        self,
        name: str,
        parent_id: int,                     # -1 for roots (children of Ground)
        joint: JointType,
        axis: np.ndarray,                   # joint axis in parent frame
        X_ref: Optional[np.ndarray] = None, # 4x4: parent->body at q=0 (X_PF*X_MB)
        mass: float = 1.0,
        q0: float = 0.0,
        u0: float = 0.0,
    ) -> int:
        """Add one body. Returns its body_id (0-indexed integer)."""
        i = self.n_bodies
        self.n_bodies += 1
        self.parent[i] = parent_id
        self.jtype[i]  = int(joint)
        self.jaxis[i]  = np.asarray(axis, dtype=np.float64)
        if X_ref is not None:
            self.X_ref[i] = np.asarray(X_ref, dtype=np.float64)
        self.mass[i]   = mass
        self.q[i]      = q0
        self.u[i]      = u0
        self.bname[i]  = name
        self._ready    = False
        return i
 
    def add_atoms(
        self,
        body_id: int,
        stations: np.ndarray,           # (K, 3) positions in body frame
        masses:   Optional[np.ndarray] = None,
        elements: Optional[np.ndarray] = None,
    ) -> slice:
        """Bulk-add atoms to a body. Returns the slice they occupy."""
        K  = len(stations)
        j0 = self.n_atoms
        self.n_atoms += K
        self.ab[j0:j0+K]      = body_id
        self.station[j0:j0+K] = stations
        if masses   is not None: self.amass[j0:j0+K]   = masses
        if elements is not None: self.element[j0:j0+K] = elements
        return slice(j0, j0+K)
 
    # ---- setup ---------------------------------------------------------------
 
    def finalize(self):
        """
        BFS topological sort of the body forest.
        Guarantees parents always appear before their children in _topo.
        Call once after all add_body() / add_atoms() calls.
        """
        n  = self.n_bodies
        ch = [[] for _ in range(n)]
        q  = []
        for i in range(n):
            p = self.parent[i]
            if p < 0:
                q.append(i)
            else:
                ch[p].append(i)
        order, head = [], 0
        while head < len(q):
            node = q[head]; head += 1
            order.append(node)
            q.extend(ch[node])
        if len(order) != n:
            raise ValueError(
                "Body graph is disconnected -- every body must trace to a root"
            )
        self._topo[:n] = order
        self._ready = True
 
    # ---- realize_position ----------------------------------------------------
 
    def forward_kinematics(self):
        """
        Pass 1a (base -> tip): position kinematics.
        Corresponds to Simbody's realizePosition stage.
 
        For each body i in topological order (parents guaranteed before children):
 
            T_joint  = joint_transform(q[i], axis[i])   -- X_FM(q): the moving piece
            T_local  = T_joint @ X_ref[i]               -- X_PB: parent->body transform
            X_world[i] = X_world[parent] @ T_local      -- X_GB: world transform
 
        X_world[i] interpretation:
            X_world[i, :3, :3] = R_GB  -- body orientation in Ground
                                          columns = [body_x, body_y, body_z] in world
            X_world[i, :3,  3] = t_GB  -- body origin position in world
 
        Atom scatter (vectorized, O(n_atoms)):
            pos_world[j] = R_GB[body[j]] @ station[j] + t_GB[body[j]]
            Implemented as a batched einsum for cache efficiency.
        """
        assert self._ready, "Call finalize() before forward_kinematics()"
 
        n  = self.n_bodies
        na = self.n_atoms
 
        for idx in range(n):
            i = self._topo[idx]
            p = self.parent[i]
 
            T_j     = joint_transform(self.jtype[i], self.jaxis[i], self.q[i])
            T_local = T_j @ self.X_ref[i]
 
            if p < 0:
                self.X_world[i] = T_local
            else:
                self.X_world[i] = self.X_world[p] @ T_local
 
        if na > 0:
            # Bw[j] = 4x4 world transform of atom j's parent body
            Bw = self.X_world[self.ab[:na]]        # (na, 4, 4)
            R  = Bw[:, :3, :3]                     # (na, 3, 3)
            t  = Bw[:, :3,  3]                     # (na, 3)
            # pos_world[j] = R[j] @ station[j] + t[j]
            self.pos_world[:na] = np.einsum('bij,bj->bi', R, self.station[:na]) + t

        _compute_spatial_inertia(self)
 
    # ---- realize_velocity ----------------------------------------------------
 
    def realize_velocity(self):
        """
        Pass 1b (base -> tip): velocity kinematics.
        Corresponds to Simbody's realizeVelocity stage.
        Must be called after forward_kinematics() (needs current X_world).
 
        Recursion (Featherstone Eq. 5.3):
            V_GB[i] = Phi^T(r_i) * V_GB[parent] + H[i] * u[i]
 
        Phi^T (outward velocity shift) acts on V_parent = [omega_p, v_p]:
            omega_child = omega_p
            v_child     = v_p - r x omega_p
        where:
            r = t_GB[child] - t_GB[parent]   (vector from parent origin to child origin, in Ground)
            x = cross product
 
        Physical meaning of the shift:
            If a rigid parent body has angular velocity omega_p and its origin moves
            at v_p, then a point at displacement r from its origin has linear velocity
            v_p + omega_p x r.  Rearranging for the child origin convention gives
            v_child = v_p - r x omega_p.
 
        H[i] * u[i] -- joint's direct contribution to velocity:
            PIN:       [ax * u, 0, 0, 0]  -- pure angular, no linear at joint origin
            PRISMATIC: [0, 0, 0, ax * u]  -- pure linear, no angular
            WELD:      zero vector
 
        V_GB[i] storage:
            V_GB[i, 0:3] = omega  (angular velocity in Ground)
            V_GB[i, 3:6] = v      (linear velocity of body ORIGIN in Ground)
 
        NOT YET COMPUTED (deferred to ABA):
            Coriolis acceleration a[i] = Phi^T * a[parent] + A_mobilizer
            Gyroscopic force b[i] = m * [omega x (J*omega),  omega x (omega x r_com)]
        These are needed for the ABA bias force z[i].
        """
        assert self._ready, "Call finalize() before realize_velocity()"
 
        n = self.n_bodies
 
        for idx in range(n):
            i = self._topo[idx]
            p = self.parent[i]
 
            if p < 0:
                V_parent = np.zeros(6)
            else:
                V_parent = self.V_GB[p]
 
            omega_p = V_parent[:3]
            v_p     = V_parent[3:]
 
            # r = vector from parent origin to this body's origin, in Ground
            if p < 0:
                r = np.zeros(3)
            else:
                r = self.X_world[i, :3, 3] - self.X_world[p, :3, 3]
 
            # Phi^T * V_parent
            omega_shifted = omega_p
            v_shifted     = v_p - np.cross(r, omega_p)
 
            # H * u
            H = H_matrix(self.jtype[i], self.jaxis[i])
            V_joint = H @ np.atleast_1d(self.u[i]) if H.shape[1] > 0 else np.zeros(6)
 
            self.V_GB[i, :3] = omega_shifted + V_joint[:3]
            self.V_GB[i, 3:] = v_shifted     + V_joint[3:]

            # Coriolis bias: V_GB[i] × (H[i]*u[i])  (spatial velocity cross product)
            # Required by ABA Pass 2 as the per-body centripetal/coriolis term.
            self.c_bias[i] = _spatial_vel_cross(self.V_GB[i], V_joint)

            if _ABA_DEBUG:
                _assert_finite(self.V_GB[i],   f"V_GB[{i}]",   "realize_velocity", i)
                _assert_finite(self.c_bias[i], f"c_bias[{i}]", "realize_velocity", i)

    # ---- ABA: forward dynamics (Featherstone O(n) algorithm) ----------------

    def _realize_articulated_body_inertia(self):
        """
        Pass 2 (tip -> base): articulated body inertia (ABA).
        Corresponds to Simbody's realizeDynamics stage.

        Must be called after forward_kinematics() (needs Mk_G, X_world),
        realize_velocity() (needs V_GB, c_bias), and
        project_forces_to_generalized() (needs Q).

        Algorithm (Featherstone RBDA §7.3, Algorithm 7.4, Ground-frame):

          Initialise for all bodies:
            I_A[i]  = Mk_G[i]                           (spatial body inertia)
            pA[i]   = V_GB[i] ×* (Mk_G[i] @ V_GB[i])   (gyroscopic bias force)

          Tip-to-base pass:
            U       = I_A[i] @ H_col                    (6-vector, 1-DOF joints)
            d       = H_col . U                          (scalar effective inertia)
            u_bar   = Q[i] - H_col . pA[i]
            Ia      = I_A[i] - outer(U, U) / d           (projected inertia)
            pa      = pA[i] + Ia @ c_bias[i] + U*(u_bar/d)
            I_A[p] += Phi(r) @ Ia @ Phi(r)^T
            pA[p]  += Phi(r) @ pa

          WELD joints (0 DOF): Ia = I_A[i], pa = pA[i] + I_A[i] @ c_bias[i].

        Stores _aba_U, _aba_d, _aba_u_bar for use by _realize_acceleration.
        """
        assert self._ready, "Call finalize() before _realize_articulated_body_inertia()"
        n = self.n_bodies

        _assert_finite(self.Mk_G[:n],  "Mk_G",  "_realize_articulated_body_inertia/init")
        _assert_finite(self.V_GB[:n],  "V_GB",  "_realize_articulated_body_inertia/init")
        _assert_finite(self.Q[:n],     "Q",     "_realize_articulated_body_inertia/init")
        _assert_finite(self.c_bias[:n],"c_bias","_realize_articulated_body_inertia/init")
        if _ABA_DEBUG:
            for i in range(n):
                m_ii = float(self.Mk_G[i, 3, 3])
                if m_ii < 0.0:
                    raise RuntimeError(
                        f"_realize_articulated_body_inertia: body {i} has "
                        f"Mk_G[{i},3,3] = {m_ii:g} < 0 (corrupted spatial inertia). "
                        f"Did forward_kinematics() run before this call?"
                    )

        # Initialise
        self._aba_I_A[:n] = self.Mk_G[:n]
        for i in range(n):
            h = self.Mk_G[i] @ self.V_GB[i]
            self._aba_pA[i] = _spatial_force_cross(self.V_GB[i], h)

        _assert_finite(self._aba_pA[:n], "_aba_pA", "_realize_articulated_body_inertia/pA_init")

        # Tip-to-base
        for idx in range(n - 1, -1, -1):
            i   = self._topo[idx]
            p   = int(self.parent[i])
            dof = int(JOINT_DOF[self.jtype[i]])

            if dof > 0:
                H    = H_matrix(self.jtype[i], self.jaxis[i])  # (6, 1)
                Hcol = H[:, 0]
                U    = self._aba_I_A[i] @ Hcol                 # (6,)
                d    = float(Hcol @ U)
                self._aba_U[i]     = U
                self._aba_d[i]     = d
                self._aba_u_bar[i] = (
                    (float(self.Q[i]) - float(Hcol @ self._aba_pA[i]))
                    if d > 1e-15 else 0.0
                )
            else:
                self._aba_U[i]     = np.zeros(6)
                self._aba_d[i]     = 0.0
                self._aba_u_bar[i] = 0.0

            if p < 0:
                continue

            r   = self.X_world[i, :3, 3] - self.X_world[p, :3, 3]
            Phi = _phi6(r)

            if dof > 0 and self._aba_d[i] > 1e-15:
                d  = self._aba_d[i]
                U  = self._aba_U[i]
                Ia = self._aba_I_A[i] - np.outer(U, U) / d
                pa = (self._aba_pA[i]
                      + Ia @ self.c_bias[i]
                      + U * (self._aba_u_bar[i] / d))
            else:
                Ia = self._aba_I_A[i]
                pa = self._aba_pA[i] + Ia @ self.c_bias[i]

            self._aba_I_A[p] += Phi @ Ia @ Phi.T
            self._aba_pA[p]  += Phi @ pa

            if _ABA_DEBUG:
                _assert_finite(self._aba_I_A[p], f"_aba_I_A[{p}]",
                               "_realize_articulated_body_inertia/propagate", p)
                _assert_finite(self._aba_pA[p],  f"_aba_pA[{p}]",
                               "_realize_articulated_body_inertia/propagate", p)
                if self._aba_d[i] > 1e-15:
                    diag = np.diag(self._aba_I_A[p])
                    if np.any(diag[:3] < -1e-6):
                        raise RuntimeError(
                            f"_realize_articulated_body_inertia: _aba_I_A[{p}] "
                            f"has negative angular diagonal after child {i}: "
                            f"{diag[:3]}  (projected inertia may be ill-conditioned).")

    def _realize_acceleration(self,
                               gravity: Optional[np.ndarray] = None) -> None:
        """
        Pass 3 (base -> tip): acceleration propagation (ABA).
        Corresponds to Simbody's realizeAcceleration stage.

        Must be called after _realize_articulated_body_inertia() (Pass 2).

        Algorithm (Featherstone RBDA §7.3, Algorithm 7.4, Ground-frame):

          A_GB[root] = a_base  (zero for no gravity; [0; -g] for gravity field)
          For each body i in topological order:
            A_prop  = Phi(r)^T @ A_GB[parent] + c_bias[i]  (shifted + coriolis)
            udot[i] = (u_bar[i] - U[i] . A_prop) / d[i]   (1-DOF joint)
            A_GB[i] = A_prop + H[i] * udot[i]

          WELD joints: udot[i] = 0,  A_GB[i] = A_prop.

        Sets rbs.udot[:n_bodies] and rbs.A_GB[:n_bodies].

        gravity: 3-vector in Ground frame (default zero).
            MD usage: leave at zero -- OpenMM forces arrive through Q[i].
        """
        assert self._ready, "Call finalize() before _realize_acceleration()"
        n = self.n_bodies

        if gravity is None:
            gravity = np.zeros(3)

        a_base = np.zeros(6)
        a_base[3:] = -gravity          # spatial gravity: [0_angular; -g_linear]

        for idx in range(n):
            i = self._topo[idx]
            p = int(self.parent[i])

            if p < 0:
                A_prop = a_base.copy()
            else:
                r      = self.X_world[i, :3, 3] - self.X_world[p, :3, 3]
                Phi_T  = _phi6(r).T                      # [[I, 0], [-rx, I]]
                A_prop = Phi_T @ self.A_GB[p] + self.c_bias[i]

            dof = int(JOINT_DOF[self.jtype[i]])
            if dof > 0 and self._aba_d[i] > 1e-15:
                H      = H_matrix(self.jtype[i], self.jaxis[i])
                udot_i = ((self._aba_u_bar[i]
                           - float(self._aba_U[i] @ A_prop))
                          / self._aba_d[i])
                self.udot[i] = udot_i
                self.A_GB[i] = A_prop + H[:, 0] * udot_i
                if _ABA_DEBUG:
                    _assert_finite(np.array([udot_i]), f"udot[{i}]",
                                   "_realize_acceleration", i)
                    _assert_finite(self.A_GB[i], f"A_GB[{i}]",
                                   "_realize_acceleration", i)
            else:
                self.udot[i] = 0.0
                self.A_GB[i] = A_prop
 
    # ---- diagnostics ---------------------------------------------------------
 
    def summary(self):
        print("-" * 60)
        print(f"  RigidBodySystem  |  {self.n_bodies} bodies  |  {self.n_atoms} atoms")
        print(f"  root_welded = {self.root_welded}")
        print("-" * 60)
        print(f"  {'idx':>4}  {'name':<14}  {'parent':>6}  {'joint':<10}  {'axis':<22}  q")
        print(f"  {'-'*4}  {'-'*14}  {'-'*6}  {'-'*10}  {'-'*22}  ---")
        for i in range(min(self.n_bodies, 20)):
            jname = JointType(self.jtype[i]).name
            ax    = self.jaxis[i]
            print(f"  {i:>4}  {str(self.bname[i]):<14}  {self.parent[i]:>6}  "
                  f"{jname:<10}  [{ax[0]:+.2f} {ax[1]:+.2f} {ax[2]:+.2f}]  {self.q[i]:.3f}")
        if self.n_bodies > 20:
            print(f"  ... {self.n_bodies - 20} more bodies ...")
        print()
        print("  H-matrices for first 6 bodies:")
        for i in range(min(self.n_bodies, 6)):
            H   = H_matrix(self.jtype[i], self.jaxis[i])
            ax  = self.jaxis[i]
            dof = H.shape[1]
            print(f"    body {i} ({self.bname[i]}, {JointType(self.jtype[i]).name}, "
                  f"axis=[{ax[0]:.2f},{ax[1]:.2f},{ax[2]:.2f}]) -> "
                  f"H shape {H.shape}, DOF={dof}")
            if dof > 0:
                labels = ['wx', 'wy', 'wz', 'vx', 'vy', 'vz']
                for row in range(6):
                    vals = '  '.join(f'{H[row, c]:+.1f}' for c in range(dof))
                    print(f"        {labels[row]}: {vals}")
        print("-" * 60)
 
 
# ==============================================================================
# OPENMM FORCE PIPELINE
#
# Each MD step, the full pipeline is:
#
#   rbs.forward_kinematics()              -- q -> X_world, pos_world
#   rbs.realize_velocity()               -- u -> V_GB
#   mock_openmm_forces(rbs)              -- [MOCK] pos_world -> F_atom_world
#   scatter_atom_forces(rbs)             -- F_atom_world -> F_body_spatial
#   project_forces_to_generalized(rbs)   -- F_body_spatial -> Q  (J^T F)
#   rbs._realize_articulated_body_inertia()  -- ABA pass 2
#   rbs._realize_acceleration()              -- ABA pass 3 -> udot
#   integrate: u += udot*dt, q += u*dt
# ==============================================================================
 
def mock_openmm_forces(rbs: RigidBodySystem) -> None:
    """
    MOCK PLACEHOLDER for the OpenMM force evaluation.
 
    In production this function will:
      1. Send rbs.pos_world[:rbs.n_atoms] (shape: n_atoms x 3, in Ground frame)
         to OpenMM via context.setPositions().
      2. Call context.getState(getForces=True).
      3. Read back per-atom forces in Ground frame (same coordinate system).
      4. Write them into rbs.F_atom_world[:rbs.n_atoms].
 
    This mock does nothing: F_atom_world keeps its current value
    (all zeros after __init__).  The function signature and array
    contract are final and will not change.
 
    Contract:
      Input:  rbs.pos_world[:rbs.n_atoms]    shape (n_atoms, 3)  Ground frame
      Output: rbs.F_atom_world[:rbs.n_atoms] shape (n_atoms, 3)  Ground frame
 
    Units: match OpenMM convention (kJ/mol/nm or kcal/mol/A depending on system).
    OpenMM forces are already in Ground (world) frame -- no rotation needed.
    """
    pass  # replace with: rbs.F_atom_world[:rbs.n_atoms] = openmm_context.getForces()
 
 
def _compute_spatial_inertia(rbs: 'RigidBodySystem') -> None:
    """
    Compute Mk_G[i] (6x6 spatial inertia in Ground frame) for all bodies.
    Called at the end of forward_kinematics() whenever atom positions change.

    For a body with atoms j at world-frame stations c_j = pos_world[j] - t_GB[i]:

        Mk_G[i] = sum_j m_j * [ |c_j|^2 I - c_j c_j^T    skew(c_j)  ]
                               [ -skew(c_j)                    I      ]

    Upper-left  (3x3): inertia tensor about body origin (parallel-axis theorem)
    Upper-right (3x3): m * skew(c)
    Lower-left  (3x3): -m * skew(c)  (antisymmetric partner of upper-right)
    Lower-right (3x3): m * I  (translational inertia)

    Fully vectorised over atoms via np.add.at scatter.
    """
    n, na = rbs.n_bodies, rbs.n_atoms
    rbs.Mk_G[:n] = 0.0
    if na == 0:
        return

    b  = rbs.ab[:na]                                          # (na,) body index
    m  = rbs.amass[:na]                                       # (na,) mass
    c  = rbs.pos_world[:na] - rbs.X_world[b, :3, 3]          # (na, 3) station in G
    c2 = np.einsum('ij,ij->i', c, c)                          # (na,) ||c||^2

    _assert_finite(rbs.pos_world[:na], "pos_world", "_compute_spatial_inertia")
    _assert_finite(c,                  "station_G",  "_compute_spatial_inertia")
    if _ABA_DEBUG and np.any(m <= 0.0):
        bad = int(np.argmax(m <= 0.0))
        raise RuntimeError(
            f"_compute_spatial_inertia: atom {bad} has non-positive mass "
            f"amass[{bad}] = {m[bad]:g}.  All atom masses must be > 0."
        )

    # Upper-left 3x3: m * (|c|^2 delta_rs - c_r c_s)
    for r in range(3):
        for s in range(3):
            vals = m * (c2 * float(r == s) - c[:, r] * c[:, s])
            np.add.at(rbs.Mk_G[:, r, s], b, vals)

    # Upper-right 3x3: m * skew(c),  Lower-left 3x3: -m * skew(c)
    # skew(c)[r,s] = sgn * c[ci] for non-zero off-diagonal entries:
    _sk = [(0, 1, 2, -1.0), (0, 2, 1, +1.0),
           (1, 0, 2, +1.0), (1, 2, 0, -1.0),
           (2, 0, 1, -1.0), (2, 1, 0, +1.0)]
    for r, s, ci, sgn in _sk:
        vals = sgn * m * c[:, ci]
        np.add.at(rbs.Mk_G[:, r,     3 + s], b,  vals)  # upper-right
        np.add.at(rbs.Mk_G[:, 3 + r, s    ], b, -vals)  # lower-left

    # Lower-right 3x3 diagonal: m * I
    for r in range(3):
        np.add.at(rbs.Mk_G[:, 3 + r, 3 + r], b, m)


def scatter_atom_forces(rbs: RigidBodySystem) -> None:
    """
    Sum per-atom forces (Ground frame) into per-body spatial forces.
 
    Must be called after mock_openmm_forces() has filled F_atom_world.
 
    For each atom j belonging to body i:
        torque contribution:  F_body[i, 0:3] += moment_arm[j] x F_atom[j]
        force  contribution:  F_body[i, 3:6] += F_atom[j]
 
    moment_arm[j] = pos_world[j] - t_GB[body[j]]
        = vector from body origin to atom position, in Ground frame.
 
    The cross product moment_arm x force gives the torque that the atom's
    force exerts about the body's origin, expressed in Ground frame.
 
    Result in rbs.F_body_spatial:
        [:, 0:3] = total torque about body origin, Ground frame
        [:, 3:6] = total force on body, Ground frame
 
    Cost: O(n_atoms), fully vectorized.
    np.add.at is used for scatter (handles multiple atoms per body correctly).
    """
    na = rbs.n_atoms
    rbs.F_body_spatial[:rbs.n_bodies] = 0.0
    if na == 0:
        return
 
    body_origins = rbs.X_world[rbs.ab[:na], :3, 3]     # (na, 3)  t_GB per atom
    moment_arms  = rbs.pos_world[:na] - body_origins    # (na, 3)  r from origin to atom
    torques      = np.cross(moment_arms, rbs.F_atom_world[:na])   # (na, 3)
 
    np.add.at(rbs.F_body_spatial, (rbs.ab[:na], slice(0, 3)), torques)
    np.add.at(rbs.F_body_spatial, (rbs.ab[:na], slice(3, 6)), rbs.F_atom_world[:na])
 
 
def project_forces_to_generalized(rbs: RigidBodySystem) -> None:
    """
    Pass 2 tip->base: project spatial body forces to generalized forces.
 
    Must be called after scatter_atom_forces() has filled F_body_spatial.
 
    Computes Q = J^T F via the Phi tip-to-base recursion.
    This avoids forming the full system Jacobian J explicitly (O(n^2)).
 
    For each body i in REVERSE topological order (leaves first):
        Q[i]      = H[i]^T @ F_body_spatial[i]    -- project to free DOF
        F[parent] += Phi(r) @ F[i]                -- shift force inward
 
    Phi(r) applied to spatial force F = [tau, f]:
        tau_shifted = tau + r x f    (torque shifts with moment arm)
        f_shifted   = f              (force magnitude is preserved)
    where r = t_GB[child] - t_GB[parent]  (in Ground)
 
    Physical meaning: the child body's force and torque, when transferred
    to the parent's reference point, gains an additional moment r x f.
 
    Result in rbs.Q[:n_bodies]:
        Q[i] = generalized force for body i's joint DOF.
        Feeds into ABA Pass 2 as the applied tau[i].
        NOT udot -- that comes from ABA Pass 3.
 
    This implements Q = J^T F in Jain's notation:
        Q = H^T * (accumulated tip-to-base spatial force)
    O(n) via Phi recursion instead of O(n^2) explicit Jacobian.
    """
    n = rbs.n_bodies
    F = rbs.F_body_spatial[:n].copy()   # working copy; do not mutate original
 
    for idx in range(n - 1, -1, -1):
        i = rbs._topo[idx]
        p = rbs.parent[i]
 
        H        = H_matrix(rbs.jtype[i], rbs.jaxis[i])
        rbs.Q[i] = float((H.T @ F[i])[0]) if H.shape[1] > 0 else 0.0
 
        if p >= 0:
            r       = rbs.X_world[i, :3, 3] - rbs.X_world[p, :3, 3]
            tau_i   = F[i, :3]
            force_i = F[i, 3:]
            F[p, :3] += tau_i + np.cross(r, force_i)
            F[p, 3:] += force_i
 
 
 
# ==============================================================================
# LOOP CLOSURE CONSTRAINTS
#
# When the molecular bond graph has cycles (disulfide bridges, metal coordination,
# cross-links in collagen, knot-topology proteins), the spanning-tree union-find
# leaves certain bonds as "loop closure bonds".  These are NOT rigid connections --
# they are holonomic distance constraints:
#
#   p_k(q) = |pos_i(q) - pos_j(q)| - d0_k = 0
#
# This mirrors Simbody's Constraint::Rod.  The constraint Jacobian is:
#   G_k[b] = r_hat . (dpos_i/dq_b - dpos_j/dq_b)
#
# where dpos/dq_b is the partial velocity Jacobian of atom pos w.r.t. DOF b.
# For a PIN joint b with axis a_b and origin o_b (in Ground):
#   dpos_atom/dq_b = a_b x (pos_atom - o_b)   [for ancestor joints only]
#
# Constraint enforcement: iterative SHAKE in generalized coordinates.
# Each iteration is O(path_length_to_root) per constraint.
# For n_constraints << n_bodies this is negligible.
#
# References:
#   Ryckaert et al., J. Comput. Phys. 23 (1977): SHAKE
#   Featherstone RBDA Ch. 8: constrained dynamics
#   Simbody MatterSubsystem: G M^{-1} G^T lambda = G udot0 - b
# ==============================================================================
 
def _atom_jacobian_col(rbs: RigidBodySystem, rbs_atom_idx: int) -> dict:
    """
    Partial velocity Jacobian for one atom: dpos_atom/dq_b for each ancestor DOF b.
 
    Returns dict {body_id: 3-vector dpos/dq_b} for bodies with active DOF
    that are ancestors of the atom's body.
 
    For a PIN joint b (axis a_b in parent frame, body origin o_b in Ground):
        dpos/dq_b = R_parent @ a_b  x  (pos_atom - o_b)
    where R_parent is the rotation of b's parent body.
 
    Cost: O(depth of body in tree).  For proteins: O(2 * n_residues).
    """
    j    = rbs_atom_idx
    b    = int(rbs.ab[j])
    pos  = rbs.pos_world[j]
    jac  = {}
    cur  = b
    while cur >= 0:
        dof = int(JOINT_DOF[rbs.jtype[cur]])
        if dof > 0:
            # Joint axis in world frame: jaxis[cur] is in PARENT frame
            p = int(rbs.parent[cur])
            R_par = rbs.X_world[p, :3, :3] if p >= 0 else np.eye(3)
            ax_w  = R_par @ rbs.jaxis[cur]
            ax_w /= (np.linalg.norm(ax_w) + 1e-15)
            o_b   = rbs.X_world[cur, :3, 3]   # joint origin in Ground
            jt    = int(rbs.jtype[cur])
            if jt == JointType.PIN or jt == JointType.FREE:
                jac[cur] = np.cross(ax_w, pos - o_b)
            elif jt == JointType.PRISMATIC:
                jac[cur] = ax_w.copy()
        cur = int(rbs.parent[cur])
    return jac
 
 
def enforce_constraints(rbs: RigidBodySystem,
                        max_iter: int = 50,
                        tol: float = 1e-4) -> int:
    """
    Iterative SHAKE in generalized coordinates.
 
    For each constraint k = (ri, rj, d0):
      r    = pos_world[ri] - pos_world[rj]
      viol = |r| - d0
      if |viol| < tol: skip
 
      Ji = dpos_i/dq  (Jacobian dict for atom ri)
      Jj = dpos_j/dq  (Jacobian dict for atom rj)
      G[b] = r_hat . (Ji[b] - Jj[b])  for all ancestor DOFs b
 
      dq = -viol / (sum_b G[b]^2 + eps)
      q[b] += dq * G[b]  for all b in G
 
      Recompute FK after each constraint update.
 
    Iterates until max_violation < tol or max_iter reached.
 
    Returns number of iterations taken.
 
    Complexity: O(max_iter * n_constraints * tree_depth).
    Parallelization: constraints can be processed in parallel IF they share
    no common DOFs (similar to colored SHAKE); serial for now.
 
    NOTE: This is position-level SHAKE only.  Call enforce_velocity_constraints()
    after realize_velocity() to apply the velocity-level (RATTLE) correction.
    """
    nc = rbs.n_constraints
    if nc == 0:
        return 0
 
    for it in range(max_iter):
        max_viol = 0.0
 
        for k in range(nc):
            ri = int(rbs.con_ri[k])
            rj = int(rbs.con_rj[k])
            d0 = float(rbs.con_d0[k])
 
            r    = rbs.pos_world[ri] - rbs.pos_world[rj]
            d    = float(np.linalg.norm(r))
            viol = d - d0
            max_viol = max(max_viol, abs(viol))
            if abs(viol) < tol * 0.1:
                continue
 
            r_hat = r / (d + 1e-15)
 
            Ji = _atom_jacobian_col(rbs, ri)
            Jj = _atom_jacobian_col(rbs, rj)
 
            all_dofs = set(Ji) | set(Jj)
            G_sq = 0.0
            G    = {}
            for b in all_dofs:
                ji = Ji.get(b, np.zeros(3))
                jj = Jj.get(b, np.zeros(3))
                g  = float(r_hat @ (ji - jj))
                G[b]  = g
                G_sq += g * g
 
            if G_sq < _SHAKE_DEGEN_TOL:
                continue   # near-degenerate: constraint insensitive to all DOFs

            step = -viol / G_sq
            if abs(step) > _SHAKE_MAX_STEP:   # cap to prevent runaway
                step = np.sign(step) * _SHAKE_MAX_STEP
            _assert_finite(np.array([step]), "step", "enforce_constraints")
            for b, g in G.items():
                rbs.q[b] += step * g

            rbs.forward_kinematics()
 
        if max_viol < tol:
            return it + 1
 
    return max_iter  # did not fully converge
 
 
def enforce_velocity_constraints(rbs: 'RigidBodySystem',
                                  max_iter: int = 50,
                                  tol: float = 1e-4) -> int:
    """
    Iterative velocity-level SHAKE (RATTLE) in generalized coordinates.

    Must be called AFTER realize_velocity() has been run with the current u.
    Modifies rbs.u[:] and re-calls realize_velocity() after each correction.

    For each constraint k = (ri, rj, d0):
        r_hat   = (pos_world[ri] - pos_world[rj]) / |r|    [fixed: positions unchanged]
        vel_dot = r_hat . (v_atom[ri] - v_atom[rj])         [driven to 0]
        G[b]    = r_hat . (Ji[b] - Jj[b])  for ancestor DOFs b
        mu      = vel_dot / sum_b G[b]^2
        u[b]   -= mu * G[b]

    Jacobians and r_hat are pre-computed once per call (positions are constant).
    realize_velocity() is re-called after each constraint correction.

    Returns number of iterations taken (0 if nc == 0).

    Reference: Ryckaert et al., J. Comput. Phys. 23 (1977), eq. 12.
    """
    nc = rbs.n_constraints
    if nc == 0:
        return 0

    # Pre-compute r_hat and G for each constraint
    cons = []
    for k in range(nc):
        ri    = int(rbs.con_ri[k])
        rj    = int(rbs.con_rj[k])
        r_vec = rbs.pos_world[ri] - rbs.pos_world[rj]
        d     = float(np.linalg.norm(r_vec))
        if d < 1e-15:
            cons.append(None)
            continue
        r_hat    = r_vec / d
        Ji       = _atom_jacobian_col(rbs, ri)
        Jj       = _atom_jacobian_col(rbs, rj)
        all_dofs = set(Ji) | set(Jj)
        G    = {}
        G_sq = 0.0
        for b_dof in all_dofs:
            g        = float(r_hat @ (Ji.get(b_dof, np.zeros(3))
                                      - Jj.get(b_dof, np.zeros(3))))
            G[b_dof] = g
            G_sq    += g * g
        if G_sq < _SHAKE_DEGEN_TOL:
            cons.append(None)   # near-degenerate: skip this constraint
        else:
            cons.append((ri, rj, r_hat, G, G_sq))

    for it in range(max_iter):
        max_viol = 0.0
        for con in cons:
            if con is None:
                continue
            ri, rj, r_hat, G, G_sq = con

            def _av(idx: int) -> np.ndarray:
                ba = int(rbs.ab[idx])
                sw = rbs.pos_world[idx] - rbs.X_world[ba, :3, 3]
                return rbs.V_GB[ba, 3:] + np.cross(rbs.V_GB[ba, :3], sw)

            vel_dot  = float(r_hat @ (_av(ri) - _av(rj)))
            max_viol = max(max_viol, abs(vel_dot))
            if abs(vel_dot) < tol * 0.1:
                continue
            mu = vel_dot / G_sq
            if abs(mu) > _SHAKE_MAX_MU:   # cap to prevent runaway
                mu = np.sign(mu) * _SHAKE_MAX_MU
            _assert_finite(np.array([mu]), "mu", "enforce_velocity_constraints")
            for b_dof, g in G.items():
                rbs.u[b_dof] -= mu * g
            rbs.realize_velocity()

        if max_viol < tol:
            return it + 1

    return max_iter


# ==============================================================================
# DYNAMICS UTILITIES
# ==============================================================================
#
# Where do forces act?
# --------------------
# OpenMM returns a force per atom in Ground frame.  scatter_atom_forces() reduces
# these to a spatial body force (torque + force) AT the body origin:
#   F_body_spatial[i, 0:3] = sum_j moment_arm[j] x F_atom[j]   (torque, Nm)
#   F_body_spatial[i, 3:6] = sum_j F_atom[j]                    (force, N)
# The moment arm is pos_world[j] - t_GB[body[j]] (atom to body origin, Ground frame).
# Equivalently the force acts AT the atom (correct physics) but is expressed as a
# resultant + couple at the body origin.  project_forces_to_generalized() then
# extracts the component along the joint DOF axis via Q[i] = H[i]^T @ F_body[i].
#
# Inboard vs outboard atoms:
# --------------------------
# For body B with parent P (Simbody / Molmodel terminology):
#   inboard atom  -- the atom in B that is covalently bonded to P.
#                    It sits at or near the joint frame F/M location.
#                    The phi/psi bond that was CUT is the inboard bond.
#   outboard atom -- the atom in B that is covalently bonded to a CHILD body.
#                    The next joint's cut bond on the parent side.
# In our alpha body (CA + sidechain):
#   CA is BOTH inboard (from the phi N-CA cut) AND outboard (from the psi CA-C cut).
#   Sidechain atoms are neither (interior to the body).
#
# F/M frame indirection (Simbody):
# ---------------------------------
# Simbody keeps X_PF (parent -> joint frame F) and X_MB (M -> body B) separate.
# We collapse them into X_ref = X_PF * X_MB.
# This is valid because our body origins ARE at the joint locations:
#   alpha body origin = CA_i  (psi joint passes through CA_i)
#   peptide body origin = N_{i+1}  (phi joint passes through N_{i+1})
# No extra indirection needed.  If joint-frame Jacobians are required later,
# split X_ref back into X_PF + X_MB.
#
# What we draw (answer to visualization question):
# ------------------------------------------------
# Previously: a polyline through phi body (alpha) origins = CA positions.
#             This draws n_res-1 segments connecting CA_i to CA_{i+1}.
#             NOT actual covalent bonds.
# v4: white lines = covalent bonds within the same rigid body (intra-body).
#     orange lines = covalent bonds crossing a joint boundary (inter-body).
#     The orange lines ARE the phi/psi bonds (N-CA, CA-C) that define the joints.
#     For alanine dipeptide: you will see 2 orange lines (phi N-CA and psi CA-C).
# ==============================================================================
 
# RT = kT/particle in kJ/mol (OpenMM unit system: Da, nm, ps, kJ/mol)
# At T=300K: RT = 8.314e-3 * 300 = 2.494 kJ/mol
# sqrt(RT/M) with M in Da gives velocity sigma in nm/ps.
# 1 nm/ps = 10 Angstrom/ps = 1000 m/s
_R_kJ_per_molK = 8.314e-3   # kJ / (mol * K)
 
 
def compute_M_diagonal(rbs: "RigidBodySystem") -> np.ndarray:
    """
    Robust subtree mass accumulation with explicit structural checks.

    Assumptions enforced:
    1. The system is a forest (each node has ≤1 parent)
    2. No cycles in parent graph
    3. All atoms belong to valid bodies
    """

    n = rbs.n_bodies
    na = rbs.n_atoms

    parent = rbs.parent

    # ----------------------------
    # 1. Validate parent structure
    # ----------------------------
    indegree = np.zeros(n, dtype=int)
    children = [[] for _ in range(n)]

    for i in range(n):
        p = parent[i]
        if p >= n:
            raise ValueError(f"Invalid parent index {p} for body {i}")
        if p == i:
            raise ValueError(f"Self-loop detected at body {i}")
        if p >= 0:
            indegree[i] += 1
            if indegree[i] > 1:
                raise ValueError(f"Body {i} has multiple parents (not a tree)")
            children[p].append(i)

    # ----------------------------
    # 2. Cycle detection (Kahn)
    # ----------------------------
    q = deque([i for i in range(n) if indegree[i] == 0])
    visited = 0

    topo = []
    while q:
        u = q.popleft()
        topo.append(u)
        visited += 1
        for v in children[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                q.append(v)

    if visited != n:
        raise ValueError("Cycle detected in body graph (not a tree)")

    # ----------------------------
    # 3. Atom mass per body
    # ----------------------------
    M_body = np.zeros(n, dtype=np.float64)

    ab = rbs.ab[:na]
    amass = rbs.amass[:na]

    if np.any((ab < 0) | (ab >= n)):
        raise ValueError("Atom-to-body mapping contains invalid indices")

    np.add.at(M_body, ab, amass)

    # ----------------------------
    # 4. Subtree accumulation
    # ----------------------------
    M_eff = M_body.copy()

    for u in reversed(topo):  # guaranteed postorder
        p = parent[u]
        if p >= 0:
            M_eff[p] += M_eff[u]

    return M_eff
 
 
def compute_kinetic_energy(rbs: RigidBodySystem) -> float:
    """
    Kinetic energy from atom velocities: KE = 0.5 * sum_j m_j * |v_j|^2.
 
    Atom velocity:
        v_atom[j] = v_body_origin[b] + omega[b] x station_world[j]
    where:
        omega[b]          = V_GB[b, 0:3]  (angular velocity in Ground)
        v_body_origin[b]  = V_GB[b, 3:6]  (linear velocity of body origin in Ground)
        station_world[j]  = pos_world[j] - t_GB[b]  (atom offset from origin, Ground)
 
    This is exact (no mass matrix approximation).
    Call realize_velocity() before this function.
 
    Units: same as amass * velocity^2.
    """
    na = rbs.n_atoms
    if na == 0:
        return 0.0
 
    b         = rbs.ab[:na]
    omega     = rbs.V_GB[b, :3]                                  # (na, 3)
    v_origin  = rbs.V_GB[b, 3:]                                  # (na, 3)
    # station in world frame = atom world pos - body origin world pos
    sw        = rbs.pos_world[:na] - rbs.X_world[b, :3, 3]      # (na, 3)
    v_atom    = v_origin + np.cross(omega, sw)                    # (na, 3)
    return 0.5 * float(rbs.amass[:na] @ np.sum(v_atom ** 2, axis=1))
 
 
def sample_velocities(rbs: RigidBodySystem,
                      T_K: float = 300.0,
                      rng: Optional[np.random.Generator] = None) -> None:
    """
    Sample generalized velocities from the Boltzmann distribution.
 
    Algorithm (per user spec):
      1. Draw z ~ N(0, 1)
      2. Scale by sqrt(1 / M_eff[i])  (multiply by sqrt of inverse mass)
      3. Scale by sqrt(RT)
 
      u[i] = z * sqrt(RT / M_eff[i])
 
    Units: velocity in sqrt(kJ/mol / Da) = nm/ps (OpenMM SI system).
      At 300K, RT = 2.494 kJ/mol.
      For M_eff = 12 Da (carbon): sigma = sqrt(2.494/12) = 0.456 nm/ps = 456 m/s.
 
    Only DOFs with actual mobility are sampled (WELD joints get u=0).
    Sets udot[:] = 0 (forces not yet computed at new momenta).
    """
    if rng is None:
        rng = np.random.default_rng()
 
    RT    = _R_kJ_per_molK * T_K   # kJ/mol
    M_eff = compute_M_diagonal(rbs)
    n     = rbs.n_bodies
 
    for i in range(n):
        if JOINT_DOF[rbs.jtype[i]] > 0 and M_eff[i] > 0.0:
            rbs.u[i]    = rng.standard_normal() * np.sqrt(RT / M_eff[i])
        else:
            rbs.u[i]    = 0.0
    rbs.udot[:n] = 0.0
 
 
def velocity_verlet_step(rbs: RigidBodySystem, dt: float) -> float:
    """
    One Velocity Verlet (RATTLE) integration step.

    Integration order:
      1. u_half = u + 0.5*dt * udot              [half-step velocity]
      2. q_new  = q + dt * u_half                [position update, N=I assumed]
      3. forward_kinematics(q_new)                [FK: X_world, pos_world, Mk_G]
      4. enforce_constraints(rbs)                [position SHAKE on q]
      5. realize_velocity(u_half)                [V_GB, c_bias at half step]
      6. enforce_velocity_constraints(rbs)       [velocity SHAKE, RATTLE 1st half]
      7. forces -> Q -> ABA Pass 2+3 -> udot     [O(n) exact mass-matrix solve]
      8. u_new  = u_half + 0.5*dt * udot_new     [full-step velocity]
      9. realize_velocity(u_new)                 [final V_GB, c_bias]
     10. enforce_velocity_constraints(rbs)       [velocity SHAKE, RATTLE 2nd half]

    Step 7 uses the Featherstone Articulated Body Algorithm (RBDA §7.3);
    no diagonal-M approximation.

    Assumptions:
      - N = I (qdot = u).  Invalid for quaternion FREE joints.
      - Forces come from mock_openmm_forces (currently zero placeholder).

    Returns: kinetic energy at the end of the step.
    """
    n = rbs.n_bodies

    # Steps 1-2: half-step velocity, full-step position
    _assert_finite(rbs.u[:n],    "u (step start)",    "velocity_verlet_step")
    _assert_finite(rbs.udot[:n], "udot (step start)", "velocity_verlet_step")
    u_half     = rbs.u[:n] + 0.5 * dt * rbs.udot[:n]
    rbs.q[:n] += dt * u_half
    _assert_finite(u_half,     "u_half", "velocity_verlet_step")
    _assert_finite(rbs.q[:n],  "q",      "velocity_verlet_step")

    # Steps 3-4: position kinematics + position SHAKE
    rbs.forward_kinematics()
    enforce_constraints(rbs)

    # Steps 5-6: half-step velocities + velocity SHAKE (RATTLE, 1st half)
    rbs.u[:n] = u_half
    rbs.realize_velocity()
    enforce_velocity_constraints(rbs)

    # Step 7: forces -> Q -> ABA -> udot
    mock_openmm_forces(rbs)
    scatter_atom_forces(rbs)
    project_forces_to_generalized(rbs)
    rbs._realize_articulated_body_inertia()   # ABA Pass 2: tip -> base
    rbs._realize_acceleration()               # ABA Pass 3: base -> tip -> udot
    _assert_finite(rbs.udot[:n], "udot (post-ABA)", "velocity_verlet_step")

    # Steps 8-10: full-step velocity + velocity SHAKE (RATTLE, 2nd half)
    rbs.u[:n] = u_half + 0.5 * dt * rbs.udot[:n]
    rbs.realize_velocity()
    enforce_velocity_constraints(rbs)

    return compute_kinetic_energy(rbs)
 
 
def extract_cartesian_state(rbs: RigidBodySystem) -> dict:
    """
    Re-express generalized state in Cartesian coordinates (Ground frame).
 
    q (generalized position):
        -> pos_world[j]          atom positions in Ground (Angstrom if input was A)
 
    qdot = u (generalized velocity, for N=I joints):
        -> v_atom[j]             atom Cartesian velocity in Ground
           v_atom = v_body_origin + omega x station_world
 
    u (generalized speed, 1 scalar per body):
        -> rbs.u[:n_bodies]      one value per joint DOF
 
    udot (generalized acceleration):
        -> rbs.udot[:n_bodies]   one value per joint DOF (diagonal approx or ABA)
 
    Q (generalized force):
        -> rbs.Q[:n_bodies]      one value per joint DOF (from J^T F)
 
    F_body_spatial (Cartesian spatial force at body origin):
        -> rbs.F_body_spatial    shape (n_bodies, 6), [torque | force] in Ground
 
    udotdot: not computed (requires differentiating the EOM; not used in MD).
 
    Call after forward_kinematics() and realize_velocity().
    """
    na = rbs.n_atoms
    n  = rbs.n_bodies
    b  = rbs.ab[:na]
 
    omega    = rbs.V_GB[b, :3]
    v_origin = rbs.V_GB[b, 3:]
    sw       = rbs.pos_world[:na] - rbs.X_world[b, :3, 3]
    v_atom   = v_origin + np.cross(omega, sw)
 
    return {
        "pos_world":       rbs.pos_world[:na].copy(),    # (na, 3) Cartesian positions
        "v_atom":          v_atom,                        # (na, 3) Cartesian velocities
        "u":               rbs.u[:n].copy(),              # (n,)    generalized speeds
        "udot":            rbs.udot[:n].copy(),           # (n,)    generalized accels
        "Q":               rbs.Q[:n].copy(),              # (n,)    generalized forces
        "F_body_spatial":  rbs.F_body_spatial[:n].copy(), # (n, 6)  spatial body forces
        # F_body_spatial[:, 0:3] = torque about body origin in Ground
        # F_body_spatial[:, 3:6] = force on body in Ground
    }
 
 
# ==============================================================================
# AMBER prmtop/rst7 LOADER
#
# Decomposition:
#   For each protein residue i with backbone N_i, CA_i, C_i:
#     - phi PIN joint: rotation about N_i -> CA_i axis
#       parent body: N_i + omega group from residue i-1 (or N-terminus atoms)
#       child  body: CA_i + all sidechain atoms of residue i
#     - psi PIN joint: rotation about CA_i -> C_i axis
#       parent body: CA_i + sidechain
#       child  body: C_i + O_i + N_{i+1} + H_{i+1}  (rigid omega group)
#
# The peptide bond C_i -- N_{i+1} is NOT cut, so it stays rigid.
# Only the phi and psi bonds are made flexible per residue.
#
# q = 0 for all joints at the rst7 configuration.
# X_ref captures the initial geometry.
# station[atom] = pos[atom] - pos[reference_atom_of_body]
#
# Parent body origin:
#   root body    -> N-terminus N atom
#   alpha body i -> CA_i  (psi joint originates here)
#   peptide body -> N_{i+1}  (phi joint for next residue originates here)
#
# Requires: parmed  (pip install parmed)
# Limitations: single protein chain; no disulfide/cross-link handling.
#              Waters, ions, HETATM -> individual FREE bodies.
# ==============================================================================
 
# element symbol -> atomic number (fallback when parmed lacks atomic_number)
_ELEM_Z = {
    "H":1,"C":6,"N":7,"O":8,"F":9,"P":15,"S":16,
    "CL":17,"BR":35,"NA":11,"MG":12,"K":19,"CA":20,"ZN":30,"FE":26,"CU":29,
}
 
 
def _atomic_number(atom) -> int:
    """Atomic number from parmed Atom, with name-based fallback."""
    try:
        z = int(atom.atomic_number)
        if z > 0:
            return z
    except Exception:
        pass
    name = "".join(c for c in atom.name if not c.isdigit()).upper().strip()
    return _ELEM_Z.get(name[:2], _ELEM_Z.get(name[:1], 6))
 
 
def _add_comp_atoms(rbs: RigidBodySystem,
                    body_id: int,
                    atom_indices: List[int],
                    coords: np.ndarray,
                    ref_pos: np.ndarray,
                    struct) -> slice:
    """
    Add component atoms to a body.
    station[j] = coords[j] - ref_pos  (position in body frame at q=0).
    All body frames have R=I at q=0, so this is a pure world-space offset.
    Returns the slice [j0 : j0+K] occupied in rbs atom arrays.
    RBS atom rbs_j = j0 + k  <->  original atom atom_indices[k].
    """
    if not atom_indices:
        return slice(rbs.n_atoms, rbs.n_atoms)
    j0  = rbs.n_atoms
    idx = np.array(atom_indices, dtype=np.int32)
    rbs.add_atoms(
        body_id,
        stations = coords[idx] - ref_pos,
        masses   = np.array([struct.atoms[a].mass for a in atom_indices]),
        elements = np.array([_atomic_number(struct.atoms[a]) for a in atom_indices],
                            dtype=np.int32),
    )
    return slice(j0, rbs.n_atoms)