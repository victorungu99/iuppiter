#pragma once
// RBS.hpp -- RigidBodySystem: flat SoA rigid body / atom system.
//
// Design principles:
//   - Robots are static: all counts (bodies, atoms, constraints) are known at
//     construction time and all arrays are pre-allocated once. No resizing.
//   - All arrays are flat (no per-body heap objects, no linked lists).
//   - All large allocations are 64-byte aligned (one cache line).
//   - Transforms: 4x4 row-major, stride XFORM_STRIDE=16 doubles/body.
//     Only top 3 rows carry data; row 3 is [0,0,0,1] (never read).
//   - Spatial 6-vectors: stride VEC6_STRIDE=6 doubles/body.
//   - 6x6 inertia: stride MAT6_STRIDE=36 doubles/body. Full (not packed).
//   - Atoms: 3 doubles/atom for pos, station, force (stride 3).
//   - Generalized coordinates q/u/udot/Q are DOF-indexed (size = n_q_dofs),
//     not body-indexed. q_dof_start[i] is body i's first DOF offset.
//     q_is_angle[d] is nonzero if DOF d is an angular coordinate (needed for
//     NUTS angle wrapping).
//   - Builder API: add_body(), add_atoms(), add_constraint(), finalize().
//   - finalize() computes BFS topological order in topo[].

#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "AlignedAllocator.hpp"
#include "RBSTypes.hpp"
#include "Span.hpp"

#ifdef _OPENMP
#    include <omp.h>
#endif

namespace rbs {

// ---- Sparse atom Jacobian ---------------------------------------------------
//
// For atom rbs_atom_idx, walks the ancestor chain computing:
//   dpos/dq_b  for each ancestor body b with active DOF.
//
// Stored as flat parallel arrays (avoids std::map cache thrash).

struct JacEntry {
    std::array<double, 3> dpos; ///< partial velocity: 3-vector dpos_atom/dq_body
    int32_t body;
};
using SparseJac = std::vector<JacEntry>; ///< small (tree depth entries)

// ---- RigidBodySystem --------------------------------------------------------
//
// Indexing:
//   Body i:  parent[i], jtype[i], q[q_dof_start[i]], ...
//   Body i transform X_world: X_world[XFORM_STRIDE*i .. +16]
//   Body i 6-vector V_GB:     V_GB[VEC6_STRIDE*i .. +6]
//   Body i 6x6 inertia Mk_G:  Mk_G[MAT6_STRIDE*i .. +36]
//   DOF  d:  q[d], u[d], udot[d], Q[d], q_is_angle[d]
//   Atom j position:          pos_world[3*j .. +3]
//
// Thread safety: none. All methods assume single-threaded access.

struct RigidBodySystem {
    // =========================================================================
    // Capacity (set at construction, immutable thereafter)
    // =========================================================================
    int32_t cap_bodies = 0;      ///< pre-allocated body slots
    int32_t cap_atoms = 0;       ///< pre-allocated atom slots
    int32_t cap_constraints = 0; ///< pre-allocated constraint slots
    int32_t cap_q = 0;           ///< pre-allocated generalized-coordinate slots

    // =========================================================================
    // Build counters (increment during add_body / add_atoms / add_constraint;
    // equal final counts after finalize())
    // =========================================================================
    int32_t n_bodies = 0;
    int32_t n_atoms = 0;
    int32_t n_constraints = 0;
    int32_t n_bonds = 0;
    int32_t n_q = 0; ///< total generalized coordinates assigned so far

    bool root_welded = true; ///< if true, root joint DOF is ignored (root fixed)
    bool ready = false;      ///< set by finalize()

    // ---- Body SoA -----------------------------------------------------------
    AlignedVecI parent; ///< (cap_bodies,)   parent body index; -1 = root
    AlignedVecI jtype;  ///< (cap_bodies,)   JointType as int32_t
    AlignedVecI topo;   ///< (cap_bodies,)   BFS topological order (computed by finalize)
    AlignedVecD jaxis;  ///< (cap_bodies*3,) joint axis in PARENT frame (stored un-normalised)
    AlignedVecD mass;   ///< (cap_bodies,)   total body mass

    /// DOF offset CSR: body i's generalized coordinates occupy
    ///   q[ q_dof_start[i] .. q_dof_start[i+1] ).
    /// Size: cap_bodies + 1; sentinel q_dof_start[n_bodies] == n_q is
    /// written by finalize().
    AlignedVecI q_dof_start;

    // ---- Generalized coordinates (DOF-indexed, size cap_q) -----------------
    AlignedVecD q;     ///< (cap_q,) generalized positions
    AlignedVecD u;     ///< (cap_q,) generalized velocities
    AlignedVecD udot;  ///< (cap_q,) generalized accelerations
    AlignedVecD Q_gen; ///< (cap_q,) generalized forces  (Q is reserved by MSVC)

    /// Nonzero if DOF d is an angular coordinate. Used by the No-U-Turn
    /// sampler to wrap coordinates into (-pi, pi] after each leapfrog step.
    AlignedFlag q_is_angle;

    // ---- Transforms (realize_position output) --------------------------------
    AlignedVecD X_ref;   ///< (cap_bodies*XFORM_STRIDE,) constant parent->body SE3 at q=0
    AlignedVecD X_world; ///< (cap_bodies*XFORM_STRIDE,) X_GB updated by forward_kinematics

    // ---- Velocity (realize_velocity output) ---------------------------------
    AlignedVecD V_GB;   ///< (cap_bodies*VEC6_STRIDE,) spatial velocity [omega; v_origin]
    AlignedVecD A_GB;   ///< (cap_bodies*VEC6_STRIDE,) spatial acceleration (ABA pass 3)
    AlignedVecD c_bias; ///< (cap_bodies*VEC6_STRIDE,) coriolis bias

    // ---- Spatial inertia ----------------------------------------------------
    AlignedVecD Mk_G; ///< (cap_bodies*MAT6_STRIDE,) 6x6 spatial inertia in Ground frame

    // ---- Force pipeline -----------------------------------------------------
    AlignedVecD F_body_spatial; ///< (cap_bodies*VEC6_STRIDE,) [torque; force] per body
    /// Working copy used by project_forces_to_generalized (pre-allocated to
    /// avoid hot-path allocation).
    AlignedVecD F_body_work; ///< (cap_bodies*VEC6_STRIDE,) internal scratch

    // ---- ABA working arrays (tip->base pass 2, base->tip pass 3) -----------
    // NOTE: These remain per-body-indexed because the prototype ABA treats
    // every joint as single-DOF. Multi-DOF (FREE) support requires changing
    // aba_U -> (cap_bodies,6*K), aba_d -> (cap_bodies,K*K), etc.
    AlignedVecD aba_I_A;   ///< (cap_bodies*MAT6_STRIDE,) articulated body inertia
    AlignedVecD aba_pA;    ///< (cap_bodies*VEC6_STRIDE,) gyroscopic bias force
    AlignedVecD aba_U;     ///< (cap_bodies*VEC6_STRIDE,) I_A @ H (single-DOF column)
    AlignedVecD aba_d;     ///< (cap_bodies,)             H^T I_A H (scalar per body)
    AlignedVecD aba_u_bar; ///< (cap_bodies,)             Q - H^T pA (scalar per body)

    // ---- Atom SoA -----------------------------------------------------------
    AlignedVecI ab;      ///< (cap_atoms,)   atom -> body index
    AlignedVecD station; ///< (cap_atoms*3,) atom position in body frame at q=0
    AlignedVecD amass;   ///< (cap_atoms,)   per-atom mass

    // ---- Atom world positions and forces (OpenMM interface) -----------------
    /// pos_world[3*j]: world-frame position of atom j. Written by forward_kinematics.
    /// Layout is compatible with OpenMM::Vec3[] (see RBSOpenMM.hpp).
    AlignedVecD pos_world;    ///< (cap_atoms*3,)
    AlignedVecD F_atom_world; ///< (cap_atoms*3,) per-atom force from OpenMM

    // ---- Bond bookkeeping ---------------------------------------------------
    AlignedVecI bond_i;         ///< (cap_atoms,) RBS atom index
    AlignedVecI bond_j;         ///< (cap_atoms,)
    AlignedVecI bond_same_body; ///< (cap_atoms,) 1 if both atoms in same body
    AlignedVecI bond_is_loop;   ///< (cap_atoms,) 1 if loop-closure bond

    AlignedFlag atom_is_inboard;  ///< (cap_atoms,) atom is inboard across a joint
    AlignedFlag atom_is_outboard; ///< (cap_atoms,) atom is outboard across a joint

    // ---- Holonomic distance constraints (SHAKE / loop closures) ------------
    AlignedVecI con_ri; ///< (cap_constraints,) RBS atom index i
    AlignedVecI con_rj; ///< (cap_constraints,) RBS atom index j
    AlignedVecD con_d0; ///< (cap_constraints,) target distance

    // ---- Body names (optional, debug/summary only) --------------------------
    std::vector<std::string> bname; ///< (cap_bodies,)

    // =========================================================================
    // Constructor: pre-allocate all arrays to the exact final sizes.
    //
    // Parameters must be exact counts (no "max" padding needed):
    //   num_bodies:      total number of rigid bodies including Ground children
    //   num_atoms:       total number of atoms across all bodies
    //   num_constraints: number of SHAKE distance constraints
    //   num_q_dofs:      total generalized coordinates
    //                    = sum over bodies of JOINT_DOF[joint_type]
    //                    (caller computes from the topology description)
    // =========================================================================
    explicit RigidBodySystem(int32_t num_bodies,
                             int32_t num_atoms,
                             int32_t num_constraints,
                             int32_t num_q_dofs);

    // =========================================================================
    // Builder API (call before finalize)
    // =========================================================================

    /// @brief Add one body. Returns its body_id (0-indexed).
    ///
    /// @param name       Debug label.
    /// @param parent_id  Parent body id; -1 for roots (children of Ground).
    /// @param joint      Joint type.
    /// @param axis       Joint axis in parent frame (need not be normalised).
    ///                   Must point to at least 3 doubles.
    /// @param x_ref      4x4 SE3 row-major (16 doubles), constant
    ///                   parent->body transform at q=0. nullptr -> identity.
    /// @param body_mass  Total body mass (may be refined after add_atoms via
    ///                   recompute_body_masses()).
    /// @param q0         Initial generalised positions; length == JOINT_DOF[joint].
    ///                   nullptr -> zeros.
    /// @param u0         Initial generalised velocities; length == JOINT_DOF[joint].
    ///                   nullptr -> zeros.
    /// @param is_angle   Per-DOF angle flag; length == JOINT_DOF[joint].
    ///                   Nonzero if that DOF is an angular coordinate (used
    ///                   by NUTS to wrap angles into (-pi, pi]).
    ///                   nullptr -> all false (0).
    ///
    /// @note For WELD joints (0 DOF), q0 / u0 / is_angle are ignored.
    auto add_body(const std::string& name,
                  int32_t parent_id,
                  JointType joint,
                  const double* axis,
                  const double* x_ref = nullptr,
                  double body_mass = 1.0,
                  const double* q0 = nullptr,
                  const double* u0 = nullptr,
                  const std::uint8_t* is_angle = nullptr) -> int32_t;

    /// @brief Bulk-add K atoms to a body.
    ///
    /// @param body_id   Target body (must have been added via add_body).
    /// @param num_atoms Number of atoms to add.
    /// @param stations  (K,3) row-major array; position in body frame at q=0.
    /// @param masses    (K,) per-atom mass. nullptr -> 1.0 each.
    /// @return First RBS atom index j0; atoms occupy [j0, j0+K).
    auto add_atoms(int32_t body_id, int32_t num_atoms, const double* stations, const double* masses = nullptr)
        -> int32_t;

    /// @brief Register a holonomic distance constraint (SHAKE/RATTLE).
    ///
    /// @param atom_i  RBS index of atom i (must have been added via add_atoms).
    /// @param atom_j  RBS index of atom j.
    /// @param dist0   Target distance in nanometres (same units as stations).
    void add_constraint(int32_t atom_i, int32_t atom_j, double dist0);

    // =========================================================================
    // Setup (call once, after all add_body / add_atoms / add_constraint)
    // =========================================================================

    /// @brief Compute BFS topological order; seal the builder API.
    /// Writes the CSR sentinel q_dof_start[n_bodies] = n_q.
    void finalize();

    // ---- enforce_constraints (position SHAKE) --------------------------------
    //
    // Iterative SHAKE in generalized coordinates.
    //
    // For each constraint k (ri, rj, d0):
    //   r    = pos_world[ri] - pos_world[rj]
    //   viol = |r| - d0
    //   G[b] = r_hat . (J_ri[b] - J_rj[b])  for all ancestor DOFs b
    //   step = -viol / sum_b G[b]^2
    //   q[b] += step * G[b]  for all b in G
    //   forward_kinematics() after each constraint update.
    //
    // Complexity: O(max_iter * n_constraints * max_tree_depth).
    // Returns number of iterations taken.
    //
    // Precondition: forward_kinematics() has been called.
    //
    // NOTE: The GEntry / SparseJac vectors inside the loop are still
    // heap-allocated per-iteration. Defer to future pre-allocated pool.
    auto enforce_constraints(int32_t max_iter = SHAKE_MAX_ITER, double tol = SHAKE_TOL) -> int32_t;

    // ---- enforce_velocity_constraints (RATTLE) --------------------------------
    //
    // Iterative velocity-level SHAKE in generalized coordinates.
    // Returns number of iterations taken.
    //
    // Precondition: realize_velocity() has been called.
    //
    // NOTE: Same allocation caveat as enforce_constraints.
    auto enforce_velocity_constraints(int32_t max_iter = SHAKE_MAX_ITER, double tol = SHAKE_TOL) -> int32_t;

    void compute_atom_forces_openmm();

    // ---- scatter_atom_forces -------------------------------------------------
    //
    // Reduces per-atom forces (Ground frame) into per-body spatial forces.
    // Must be called after F_atom_world has been filled (e.g. from OpenMM).
    //
    // Result in F_body_spatial[VEC6_STRIDE*b]: [0:3] torque, [3:6] force.
    void scatter_atom_forces();

    // ---- project_forces_to_generalized ---------------------------------------
    //
    // Q_gen = J^T F via Phi tip-to-base recursion. O(n_bodies).
    //
    // Uses pre-allocated F_body_work scratch (no heap allocation on hot path).
    // Must be called after scatter_atom_forces().
    void project_forces_to_generalized();

    // ---- realize_articulated_body_inertia (ABA Pass 2: tip -> base) ----------
    //
    // Featherstone RBDA Algorithm 7.4.
    // Preconditions: forward_kinematics, realize_velocity, project_forces done.
    void realize_articulated_body_inertia();

    // ---- realize_acceleration (ABA Pass 3: base -> tip) ----------------------
    //
    // @param gravity 3-vector [gx,gy,gz] or nullptr (zero gravity, typical for MD).
    // Precondition: realize_articulated_body_inertia() done.
    void realize_acceleration(const double* gravity = nullptr);

    void forward_kinematics();
    void realize_velocity();

    auto compute_kinetic_energy() -> double;
    auto compute_M_diagonal() -> std::vector<double>;

    /// @brief Sample generalized velocities from the Maxwell-Boltzmann
    ///        distribution at temperature T_K.
    /// @param T_K      Temperature in Kelvin.
    /// @param rng_seed Seed for the RNG; 0 -> random device.
    void sample_velocities(double T_K, std::uint64_t rng_seed);

    /// @brief Velocity Verlet integrator, one time step.
    ///
    /// Caller must ensure F_atom_world is current from OpenMM before each call.
    /// Returns kinetic energy after the step.
    auto velocity_verlet_step(double dt) -> double;

    // =========================================================================
    // Accessors (zero-copy span views)
    // =========================================================================

    /// @brief View of atom world positions (layout-compatible with OpenMM::Vec3[]).
    [[nodiscard]] auto pos_world_span() noexcept -> Span<double> {
        return {pos_world.data(), static_cast<std::size_t>(3 * n_atoms)};
    }
    /// @brief Const view of atom world positions.
    [[nodiscard]] auto pos_world_span() const noexcept -> Span<const double> {
        return {pos_world.data(), static_cast<std::size_t>(3 * n_atoms)};
    }
    /// @brief View of per-atom force buffer (written by OpenMM wrapper).
    [[nodiscard]] auto F_atom_world_span() noexcept -> Span<double> {
        return {F_atom_world.data(), static_cast<std::size_t>(3 * n_atoms)};
    }
    /// @brief View of all generalized positions (DOF-indexed, size n_q).
    [[nodiscard]] auto q_span() noexcept -> Span<double> {
        return {q.data(), static_cast<std::size_t>(n_q)};
    }
    /// @brief View of all generalized velocities (DOF-indexed, size n_q).
    [[nodiscard]] auto u_span() noexcept -> Span<double> {
        return {u.data(), static_cast<std::size_t>(n_q)};
    }
    /// @brief View of all generalized accelerations (DOF-indexed, size n_q).
    [[nodiscard]] auto udot_span() noexcept -> Span<double> {
        return {udot.data(), static_cast<std::size_t>(n_q)};
    }
    /// @brief View of generalized forces (DOF-indexed, size n_q).
    [[nodiscard]] auto Q_span() noexcept -> Span<double> {
        return {Q_gen.data(), static_cast<std::size_t>(n_q)};
    }
    /// @brief View of angle flags (DOF-indexed, size n_q).
    [[nodiscard]] auto q_is_angle_span() const noexcept -> Span<const std::uint8_t> {
        return {q_is_angle.data(), static_cast<std::size_t>(n_q)};
    }
    /// @brief DOF offset array (size n_bodies + 1, sentinel at [n_bodies]).
    [[nodiscard]] auto q_dof_start_span() const noexcept -> Span<const int32_t> {
        return {q_dof_start.data(), static_cast<std::size_t>(n_bodies + 1)};
    }

    // =========================================================================
    // Diagnostics
    // =========================================================================
    void summary() const;

    private:
    void compute_atom_jacobian(int32_t atom_idx, SparseJac& jac);
    void atom_velocity(int32_t atom_idx, double* v_out) noexcept;

    /// @brief H-column as 6-vector (avoids materializing full H matrix).
    void h_col(JointType jt, const double* ax_norm, double* out) noexcept;

    /// @brief Q = H^T @ F (scalar projection, one per 1-DOF joint).
    auto h_T_f(JointType jt, const double* ax_norm, const double* F6) noexcept -> double;

    /// @brief H * u_val -> 6-vector h_u (joint velocity contribution).
    void h_mul_u(JointType jt, const double* ax_norm, double u_val, double* h_u) noexcept;

    /// @brief Scatter one atom's inertia contribution into Mk_G[body].
    ///
    /// Accumulates point-mass inertia at station c (in Ground frame):
    ///   upper-left  (3x3): m*(|c|^2 I - c c^T)
    ///   upper-right (3x3): m*skew(c)
    ///   lower-left  (3x3): -m*skew(c)
    ///   lower-right (3x3): m*I
    ///
    /// Caller must zero Mk before the first call per body.
    void accumulate_point_inertia(const double* c, double m, double* Mk) noexcept;

    /// @brief Compute 4x4 joint transform for body i given q_val.
    void joint_transform(JointType jt, const double* axis, double q_val, double* out) noexcept;
};

} // namespace rbs