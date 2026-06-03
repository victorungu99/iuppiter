// RBS.cpp -- RigidBodySystem constructor, builder API, finalize, simulation kernels.
//
// Compile with: -O3 -march=native -std=c++17

#include "RBS.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "OpenMMContext.hpp"
#include "RBSMath.hpp"

namespace rbs {

// ---- Constructor ------------------------------------------------------------

RigidBodySystem::RigidBodySystem(int32_t num_bodies,
                                 int32_t num_atoms,
                                 int32_t num_constraints,
                                 int32_t num_q_dofs) {
    cap_bodies = num_bodies;
    cap_atoms = num_atoms;
    cap_constraints = num_constraints;
    cap_q = num_q_dofs;

    const auto nb = static_cast<std::size_t>(num_bodies);
    const auto na = static_cast<std::size_t>(num_atoms);
    const auto nc = static_cast<std::size_t>(num_constraints);
    const auto nq = static_cast<std::size_t>(num_q_dofs);

    // ---- Body arrays -------------------------------------------------------
    parent.assign(nb, -1);
    jtype.assign(nb, 0);
    topo.assign(nb, 0);
    jaxis.assign(nb * 3, 0.0);
    mass.assign(nb, 1.0);
    bname.resize(nb);

    // DOF offset CSR: nb+1 entries (sentinel written by finalize).
    q_dof_start.assign(nb + 1, 0);

    // ---- Transforms: identity init -----------------------------------------
    X_ref.resize(nb * XFORM_STRIDE);
    X_world.resize(nb * XFORM_STRIDE);
    for (int32_t i = 0; i < num_bodies; ++i) {
        math::xform_identity(X_ref.data() + (static_cast<std::ptrdiff_t>(XFORM_STRIDE) * i));
        math::xform_identity(X_world.data() + (static_cast<std::ptrdiff_t>(XFORM_STRIDE) * i));
    }

    // ---- Spatial arrays (per-body) -----------------------------------------
    V_GB.assign(nb * VEC6_STRIDE, 0.0);
    A_GB.assign(nb * VEC6_STRIDE, 0.0);
    c_bias.assign(nb * VEC6_STRIDE, 0.0);
    Mk_G.assign(nb * MAT6_STRIDE, 0.0);
    F_body_spatial.assign(nb * VEC6_STRIDE, 0.0);
    F_body_work.assign(nb * VEC6_STRIDE, 0.0);

    // ---- ABA arrays (per-body) ---------------------------------------------
    aba_I_A.assign(nb * MAT6_STRIDE, 0.0);
    aba_pA.assign(nb * VEC6_STRIDE, 0.0);
    aba_U.assign(nb * VEC6_STRIDE, 0.0);
    aba_d.assign(nb, 0.0);
    aba_u_bar.assign(nb, 0.0);

    // ---- Generalised coordinate arrays (DOF-indexed) -----------------------
    q.assign(nq, 0.0);
    u.assign(nq, 0.0);
    udot.assign(nq, 0.0);
    Q_gen.assign(nq, 0.0);
    q_is_angle.assign(nq, 0);

    // ---- Atom arrays -------------------------------------------------------
    ab.assign(na, 0);
    station.assign(na * 3, 0.0);
    amass.assign(na, 1.0);
    pos_world.assign(na * 3, 0.0);
    F_atom_world.assign(na * 3, 0.0);
    atom_is_inboard.assign(na, 0);
    atom_is_outboard.assign(na, 0);

    // ---- Bond arrays (bonds <= atoms in practice) --------------------------
    bond_i.assign(na, 0);
    bond_j.assign(na, 0);
    bond_same_body.assign(na, 0);
    bond_is_loop.assign(na, 0);

    // ---- Constraint arrays -------------------------------------------------
    con_ri.assign(nc, 0);
    con_rj.assign(nc, 0);
    con_d0.assign(nc, 0.0);
}

// ---- add_body ---------------------------------------------------------------

auto RigidBodySystem::add_body(const std::string& name,
                               int32_t parent_id,
                               JointType joint,
                               const double* axis,
                               const double* x_ref,
                               double body_mass,
                               const double* q0,
                               const double* u0,
                               const std::uint8_t* is_angle) -> int32_t {
    if (ready) {
        throw std::runtime_error("add_body: must be called before finalize()");
    }

    const int32_t body_idx = n_bodies++;
    const int32_t dof = JOINT_DOF[static_cast<int32_t>(joint)];

    parent[body_idx] = parent_id;
    jtype[body_idx] = static_cast<int32_t>(joint);
    mass[body_idx] = body_mass;
    bname[body_idx] = name;

    jaxis[3 * body_idx + 0] = axis[0];
    jaxis[3 * body_idx + 1] = axis[1];
    jaxis[3 * body_idx + 2] = axis[2];

    // Reference transform.
    double* Xr = X_ref.data() + (static_cast<std::ptrdiff_t>(XFORM_STRIDE) * body_idx);
    if (x_ref != nullptr) {
        std::memcpy(Xr, x_ref, static_cast<std::size_t>(XFORM_STRIDE) * sizeof(double));
    } else {
        math::xform_identity(Xr);
    }
    math::xform_identity(X_world.data() + (static_cast<std::ptrdiff_t>(XFORM_STRIDE) * body_idx));

    // DOF offset: record where this body's DOFs begin, then advance n_q.
    q_dof_start[body_idx] = n_q;
    for (int32_t d = 0; d < dof; ++d) {
        const int32_t abs_d = n_q + d;
        q[abs_d] = (q0 != nullptr) ? q0[d] : 0.0;
        u[abs_d] = (u0 != nullptr) ? u0[d] : 0.0;
        q_is_angle[abs_d] = (is_angle != nullptr) ? is_angle[d] : 0u;
    }
    n_q += dof;

    ready = false;
    return body_idx;
}

// ---- add_atoms --------------------------------------------------------------

auto RigidBodySystem::add_atoms(int32_t body_id,
                                int32_t num_new_atoms,
                                const double* stations,
                                const double* masses) -> int32_t {
    if (num_new_atoms <= 0) {
        return n_atoms;
    }
    const int32_t j0 = n_atoms;
    n_atoms += num_new_atoms;

    std::fill(ab.data() + j0, ab.data() + j0 + num_new_atoms, body_id);
    std::memcpy(station.data() + (static_cast<std::ptrdiff_t>(3) * j0),
                stations,
                static_cast<std::size_t>(num_new_atoms) * 3 * sizeof(double));

    if (masses != nullptr) {
        std::memcpy(amass.data() + j0, masses, static_cast<std::size_t>(num_new_atoms) * sizeof(double));
    } else {
        std::fill(amass.data() + j0, amass.data() + j0 + num_new_atoms, 1.0);
    }

    return j0;
}

// ---- add_constraint ---------------------------------------------------------

void RigidBodySystem::add_constraint(int32_t atom_i, int32_t atom_j, double dist0) {
    if (ready) {
        throw std::runtime_error("add_constraint: must be called before finalize()");
    }
    const int32_t k = n_constraints++;
    con_ri[k] = atom_i;
    con_rj[k] = atom_j;
    con_d0[k] = dist0;
}

// ---- finalize ---------------------------------------------------------------
// BFS topological sort: guarantees parents before children in topo[].

void RigidBodySystem::finalize() {
    const int32_t n_bod = n_bodies;

    // Write CSR sentinel before validation.
    q_dof_start[n_bod] = n_q;

    // Build adjacency: children per body.
    std::vector<int32_t> n_children(static_cast<std::size_t>(n_bod), 0);
    for (int32_t i = 0; i < n_bod; ++i) {
        const int32_t p = parent[i];
        if (p >= 0) {
            ++n_children[static_cast<std::size_t>(p)];
        }
    }

    std::vector<int32_t> children_start(static_cast<std::size_t>(n_bod + 1), 0);
    for (int32_t i = 0; i < n_bod; ++i) {
        children_start[static_cast<std::size_t>(i + 1)] =
            children_start[static_cast<std::size_t>(i)] + n_children[static_cast<std::size_t>(i)];
    }

    std::vector<int32_t> children_buf(static_cast<std::size_t>(n_bod));
    std::vector<int32_t> fill_pos(static_cast<std::size_t>(n_bod), 0);
    for (int32_t i = 0; i < n_bod; ++i) {
        const int32_t p = parent[i];
        if (p >= 0) {
            const auto ps = static_cast<std::size_t>(p);
            children_buf[static_cast<std::size_t>(children_start[ps] + fill_pos[ps])] = i;
            ++fill_pos[ps];
        }
    }

    // BFS from all roots (parent < 0).
    int32_t head = 0;
    int32_t tail = 0;
    for (int32_t i = 0; i < n_bod; ++i) {
        if (parent[i] < 0) {
            topo[static_cast<std::size_t>(tail++)] = i;
        }
    }

    while (head < tail) {
        const int32_t node = topo[static_cast<std::size_t>(head++)];
        const int32_t cs = children_start[static_cast<std::size_t>(node)];
        const int32_t ce = children_start[static_cast<std::size_t>(node + 1)];
        for (int32_t k = cs; k < ce; ++k) {
            topo[static_cast<std::size_t>(tail++)] = children_buf[static_cast<std::size_t>(k)];
        }
    }

    if (tail != n_bod) {
        throw std::runtime_error("finalize: body graph is disconnected or has cycles. "
                                 "Every body must trace to a root (parent == -1).");
    }

    ready = true;
}

// ---- enforce_constraints (position SHAKE) -----------------------------------

auto RigidBodySystem::enforce_constraints(int32_t max_iter, double tol) -> int32_t {
    if (n_constraints == 0) {
        return 0;
    }

    // Diagonal joint-space mass metric (subtree mass per body, amu) — the same
    // proxy sample_velocities() uses. Immutable across iterations, so hoist it
    // out of the loop. See the note below on the inertia-vs-mass caveat.
    const std::vector<double> M_eff = compute_M_diagonal();

    SparseJac Ji;
    SparseJac Jj;

#if !NDEBUG
    int32_t n_regularized = 0;
#endif

    for (int32_t it = 0; it < max_iter; ++it) {
        double max_viol = 0.0;

        for (int32_t k = 0; k < n_constraints; ++k) {
            const int32_t ri = con_ri[k];
            const int32_t rj = con_rj[k];
            const double d0 = con_d0[k];

            const double* pi = pos_world.data() + (3 * ri);
            const double* pj = pos_world.data() + (3 * rj);

            double dr[3] = {pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]};
            const double d = std::sqrt((dr[0] * dr[0]) + (dr[1] * dr[1]) + (dr[2] * dr[2]));
            const double viol = d - d0;
            if (std::abs(viol) > max_viol) {
                max_viol = std::abs(viol);
            }
            if (std::abs(viol) < (tol * 0.1)) {
                continue;
            }

            const double inv_d = 1.0 / (d + 1.0e-15);
            const double r_hat[3] = {dr[0] * inv_d, dr[1] * inv_d, dr[2] * inv_d};

            compute_atom_jacobian(ri, Ji);
            compute_atom_jacobian(rj, Jj);

            struct GEntry {
                int32_t body;
                double g;
            };
            std::vector<GEntry> G;
            G.reserve(Ji.size() + Jj.size());

            for (const auto& e : Ji) {
                G.push_back({e.body, math::dot3(r_hat, e.dpos.data())});
            }
            for (const auto& e : Jj) {
                const double gj = math::dot3(r_hat, e.dpos.data());
                bool found = false;
                for (auto& ge : G) {
                    if (ge.body == e.body) {
                        ge.g -= gj;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    G.push_back({e.body, -gj});
                }
            }

            // Effective inverse mass along the constraint:
            //   D = G M^-1 G^T = sum_b g_b^2 / M_b      (units: nm^2 / amu)
            // This is the physically correct SHAKE denominator. The previous
            // code used sum_b g_b^2, i.e. the unit metric M = I.
            double D = 0.0;
            for (const auto& ge : G) {
                const double Mb = M_eff[static_cast<std::size_t>(ge.body)];
                if (Mb > 0.0) {
                    D += (ge.g * ge.g) / Mb;
                }
            }

            // Damped-least-squares (Tikhonov) multiplier:
            //   lambda = -viol * D / (D^2 + eps^2)
            // As D -> 0 (planar-ring loop-closure singularity) lambda -> 0, so
            // the correction rolls off smoothly instead of exploding; as D
            // grows it recovers the exact Newton multiplier -viol / D. Replaces
            // both the hard step clamp and the degeneracy skip.
            const double eps = SHAKE_REG_EPS;
            const double lambda = -viol * D / ((D * D) + (eps * eps));

#if !NDEBUG
            if ((D * D) < (eps * eps)) {
                ++n_regularized;
            }
#endif

            // Mass-weighted correction: dq_b = (1/M_b) g_b lambda.
            const int32_t* q_start_ptr = q_dof_start.data();
            for (const auto& ge : G) {
                const double Mb = M_eff[static_cast<std::size_t>(ge.body)];
                if (Mb <= 0.0) {
                    continue;
                }
                q[static_cast<std::size_t>(q_start_ptr[ge.body])] += (ge.g / Mb) * lambda;
            }
            forward_kinematics();
        }

        if (max_viol < tol) {
#if !NDEBUG
            if (it > 0 && n_regularized > 0) {
                std::fprintf(stderr,
                             "[SHAKE pos] converged in %d/%d iters, max_viol=%.3e nm, "
                             "%d regularized steps\n",
                             it + 1,
                             max_iter,
                             max_viol,
                             n_regularized);
            }
#endif
            return it + 1;
        }
    }

#if !NDEBUG
    std::fprintf(stderr,
                 "[SHAKE pos] WARNING: did not converge in %d iters "
                 "(tol=%.3e, regularized=%d). Per-constraint violations:\n",
                 max_iter,
                 tol,
                 n_regularized);
    for (int32_t k = 0; k < n_constraints; ++k) {
        const double* pi = pos_world.data() + (3 * con_ri[k]);
        const double* pj = pos_world.data() + (3 * con_rj[k]);
        double dr[3] = {pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]};
        const double d = std::sqrt(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]);
        std::fprintf(stderr,
                     "  k=%d  ri=%d rj=%d  d0=%.5f  d=%.5f  viol=%+.3e nm\n",
                     k,
                     con_ri[k],
                     con_rj[k],
                     con_d0[k],
                     d,
                     d - con_d0[k]);
    }
#endif
    return max_iter;
}

// ---- enforce_velocity_constraints (RATTLE) ----------------------------------

auto RigidBodySystem::enforce_velocity_constraints(int32_t max_iter, double tol) -> int32_t {
    if (n_constraints == 0) {
        return 0;
    }

    struct ConData {
        int32_t ri, rj;
        double r_hat[3];
        bool degenerate; // only for coincident atoms (r_hat undefined)
        std::vector<std::pair<int32_t, double>> G;
        double D; // G M^-1 G^T  (nm^2 / amu)
    };

    // Diagonal joint-space mass metric (subtree mass per body, amu). Immutable
    // across iterations and across the position/velocity solves.
    const std::vector<double> M_eff = compute_M_diagonal();

    std::vector<ConData> cons(static_cast<std::size_t>(n_constraints));
    SparseJac Ji;
    SparseJac Jj;

    const int32_t* q_start_ptr = q_dof_start.data();

#if !NDEBUG
    int32_t n_regularized = 0;
#endif

    for (int32_t k = 0; k < n_constraints; ++k) {
        ConData& c = cons[static_cast<std::size_t>(k)];
        c.ri = con_ri[k];
        c.rj = con_rj[k];

        const double* pi = pos_world.data() + (3 * c.ri);
        const double* pj = pos_world.data() + (3 * c.rj);
        double dr[3] = {pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]};
        const double dist = std::sqrt(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]);
        if (dist < 1.0e-15) {
            c.degenerate = true; // bond direction undefined
            continue;
        }
        c.degenerate = false;

        const double inv_d = 1.0 / dist;
        c.r_hat[0] = dr[0] * inv_d;
        c.r_hat[1] = dr[1] * inv_d;
        c.r_hat[2] = dr[2] * inv_d;

        compute_atom_jacobian(c.ri, Ji);
        compute_atom_jacobian(c.rj, Jj);
        c.G.reserve(Ji.size() + Jj.size());
        for (const auto& e : Ji) {
            c.G.push_back({e.body, math::dot3(c.r_hat, e.dpos.data())});
        }
        for (const auto& e : Jj) {
            const double gj = math::dot3(c.r_hat, e.dpos.data());
            bool found = false;
            for (auto& ge : c.G) {
                if (ge.first == e.body) {
                    ge.second -= gj;
                    found = true;
                    break;
                }
            }
            if (!found) {
                c.G.push_back({e.body, -gj});
            }
        }

        // D = G M^-1 G^T = sum_b g_b^2 / M_b. Mass-weighted denominator,
        // replacing the unit-metric sum_b g_b^2.
        c.D = 0.0;
        for (const auto& ge : c.G) {
            const double Mb = M_eff[static_cast<std::size_t>(ge.first)];
            if (Mb > 0.0) {
                c.D += (ge.second * ge.second) / Mb;
            }
        }
    }

    const double eps = SHAKE_REG_EPS;

    for (int32_t it = 0; it < max_iter; ++it) {
        double max_viol = 0.0;

        for (int32_t k = 0; k < n_constraints; ++k) {
            const ConData& c = cons[static_cast<std::size_t>(k)];
            if (c.degenerate) {
                continue;
            }

            double vi[3], vj[3];
            atom_velocity(c.ri, vi);
            atom_velocity(c.rj, vj);
            const double vel_dot = (c.r_hat[0] * (vi[0] - vj[0])) + (c.r_hat[1] * (vi[1] - vj[1]))
                                   + (c.r_hat[2] * (vi[2] - vj[2]));

            if (std::abs(vel_dot) > max_viol) {
                max_viol = std::abs(vel_dot);
            }
            if (std::abs(vel_dot) < (tol * 0.1)) {
                continue;
            }

            // Damped-least-squares multiplier:
            //   mu = vel_dot * D / (D^2 + eps^2)
            // -> vel_dot / D when well-conditioned, -> 0 at the singularity.
            const double mu = vel_dot * c.D / ((c.D * c.D) + (eps * eps));

#if !NDEBUG
            if ((c.D * c.D) < (eps * eps)) {
                ++n_regularized;
            }
#endif

            // Mass-weighted velocity correction: du_b = -(1/M_b) g_b mu.
            for (const auto& ge : c.G) {
                const double Mb = M_eff[static_cast<std::size_t>(ge.first)];
                if (Mb <= 0.0) {
                    continue;
                }
                u[static_cast<std::size_t>(q_start_ptr[ge.first])] -= (ge.second / Mb) * mu;
            }
            realize_velocity();
        }

        if (max_viol < tol) {
            return it + 1;
        }
    }

#if !NDEBUG
    std::fprintf(stderr,
                 "[RATTLE] WARNING: did not converge in %d iters (tol=%.3e, regularized=%d)\n",
                 max_iter,
                 tol,
                 n_regularized);
#endif
    return max_iter;
}

void RigidBodySystem::compute_atom_forces_openmm() {
    const int32_t na = n_atoms;

    // 1. Pack world Cartesian positions into OpenMM's container.
    std::vector<OpenMM::Vec3> positions(static_cast<std::size_t>(na));
    const double* pw = pos_world.data();
    for (int32_t j = 0; j < na; ++j) {
        positions[j] = OpenMM::Vec3(pw[3 * j + 0], pw[3 * j + 1], pw[3 * j + 2]);
    }

    // 2. Single OpenMM evaluation.
    std::vector<OpenMM::Vec3> forces(na);
    OpenMMContext::get().evaluateForcesFromPositionsCache(positions, forces);

    // 3. Unpack back into the flat per-atom force array scatter_atom_forces() reads.
    double* fa = F_atom_world.data();
    for (int32_t j = 0; j < na; ++j) {
        fa[3 * j + 0] = forces[j][0];
        fa[3 * j + 1] = forces[j][1];
        fa[3 * j + 2] = forces[j][2];
    }
}

// ---- scatter_atom_forces ----------------------------------------------------

void RigidBodySystem::scatter_atom_forces() {
    const int32_t num_b = n_bodies;
    const int32_t num_a = n_atoms;

    double* Fb = F_body_spatial.data();
    for (int32_t i = 0; i < num_b; ++i) {
        math::zero6(Fb + (VEC6_STRIDE * i));
    }

    if (num_a == 0) {
        return;
    }

    const int32_t* body_idx = ab.data();
    const double* pw = pos_world.data();
    const double* fa = F_atom_world.data();
    const double* Xw = X_world.data();

    for (int32_t j = 0; j < num_a; ++j) {
        const int32_t b = body_idx[j];
        const double* Xb = Xw + (XFORM_STRIDE * b);
        double* Fb_b = Fb + (VEC6_STRIDE * b);

        const double rx = pw[(3 * j) + 0] - Xb[3];
        const double ry = pw[(3 * j) + 1] - Xb[7];
        const double rz = pw[(3 * j) + 2] - Xb[11];

        const double fx = fa[(3 * j) + 0];
        const double fy = fa[(3 * j) + 1];
        const double fz = fa[(3 * j) + 2];

        Fb_b[0] += (ry * fz) - (rz * fy);
        Fb_b[1] += (rz * fx) - (rx * fz);
        Fb_b[2] += (rx * fy) - (ry * fx);
        Fb_b[3] += fx;
        Fb_b[4] += fy;
        Fb_b[5] += fz;
    }
}

// ---- project_forces_to_generalized ------------------------------------------
//
// Uses pre-allocated F_body_work (no heap allocation on this hot path).

void RigidBodySystem::project_forces_to_generalized() {
    const int32_t num_b = n_bodies;
    const int32_t* par = parent.data();
    const int32_t* tp = topo.data();
    const int32_t* jt = jtype.data();
    const double* jax = jaxis.data();
    const double* Xw = X_world.data();

    double* Q_arr = Q_gen.data();
    const int32_t* q_sp = q_dof_start.data();

    // Copy into pre-allocated working buffer (no heap allocation).
    std::memcpy(F_body_work.data(),
                F_body_spatial.data(),
                static_cast<std::size_t>(num_b) * VEC6_STRIDE * sizeof(double));

    for (int32_t idx = num_b - 1; idx >= 0; --idx) {
        const int32_t i = tp[idx];
        const int32_t p = par[i];

        double ax[3] = {jax[(3 * i)], jax[(3 * i) + 1], jax[(3 * i) + 2]};
        math::normalize3(ax);

        double* Fi = F_body_work.data() + (VEC6_STRIDE * i);

        // Q[dof] = H^T @ F[i]  (1-DOF: one scalar per body).
        Q_arr[q_sp[i]] = h_T_f(static_cast<JointType>(jt[i]), ax, Fi);

        if (p >= 0) {
            const double* Xi = Xw + (XFORM_STRIDE * i);
            const double* Xp = Xw + (XFORM_STRIDE * p);
            const double r[3] = {Xi[3] - Xp[3], Xi[7] - Xp[7], Xi[11] - Xp[11]};

            double* Fp = F_body_work.data() + (VEC6_STRIDE * p);
            const double fx = Fi[3], fy = Fi[4], fz = Fi[5];
            Fp[0] += Fi[0] + (r[1] * fz) - (r[2] * fy);
            Fp[1] += Fi[1] + (r[2] * fx) - (r[0] * fz);
            Fp[2] += Fi[2] + (r[0] * fy) - (r[1] * fx);
            Fp[3] += fx;
            Fp[4] += fy;
            Fp[5] += fz;
        }
    }
}

// ---- realize_articulated_body_inertia (ABA Pass 2) --------------------------

void RigidBodySystem::realize_articulated_body_inertia() {
    if (!ready) {
        throw std::runtime_error("realize_articulated_body_inertia: call finalize() first");
    }

    const int32_t num_b = n_bodies;
    const int32_t* par = parent.data();
    const int32_t* tp = topo.data();
    const int32_t* jt = jtype.data();
    const double* jax = jaxis.data();
    const double* Xw = X_world.data();
    const double* Mk = Mk_G.data();
    const double* VGB = V_GB.data();
    const double* Q_ = Q_gen.data();
    const double* cbias = c_bias.data();
    const int32_t* q_sp = q_dof_start.data();

    double* IA = aba_I_A.data();
    double* pA = aba_pA.data();
    double* U_ = aba_U.data();
    double* d_ = aba_d.data();
    double* ubar = aba_u_bar.data();

    for (int32_t i = 0; i < num_b; ++i) {
        std::memcpy(IA + (MAT6_STRIDE * i), Mk + (MAT6_STRIDE * i), MAT6_STRIDE * sizeof(double));
        double h[6];
        math::mat66_vec6(Mk + (MAT6_STRIDE * i), VGB + (VEC6_STRIDE * i), h);
        math::spatial_force_cross(VGB + (VEC6_STRIDE * i), h, pA + (VEC6_STRIDE * i));
    }

    for (int32_t idx = num_b - 1; idx >= 0; --idx) {
        const int32_t i = tp[idx];
        const int32_t p = par[i];
        const int32_t dof = JOINT_DOF[jt[i]];

        double ax[3] = {jax[(3 * i)], jax[(3 * i) + 1], jax[(3 * i) + 2]};
        math::normalize3(ax);

        double Hcol[6];
        h_col(static_cast<JointType>(jt[i]), ax, Hcol);

        const double* IA_i = IA + (MAT6_STRIDE * i);
        const double* pA_i = pA + (VEC6_STRIDE * i);
        const double* cb_i = cbias + (VEC6_STRIDE * i);

        double U_i[6];
        double d_i = 0.0;
        double ubar_i = 0.0;

        if (dof > 0) {
            math::mat66_vec6(IA_i, Hcol, U_i);
            d_i = math::dot3(Hcol, U_i) + math::dot3(Hcol + 3, U_i + 3);
            math::copy6(U_i, U_ + (VEC6_STRIDE * i));
            d_[i] = d_i;

            const double hT_pA = math::dot3(Hcol, pA_i) + math::dot3(Hcol + 3, pA_i + 3);
            ubar_i = (d_i > 1.0e-15) ? (Q_[q_sp[i]] - hT_pA) : 0.0;
            ubar[i] = ubar_i;
        } else {
            math::zero6(U_ + (VEC6_STRIDE * i));
            d_[i] = 0.0;
            ubar[i] = 0.0;
        }

        if (p < 0) {
            continue;
        }

        const double* Xi = Xw + (XFORM_STRIDE * i);
        const double* Xp = Xw + (XFORM_STRIDE * p);
        const double r[3] = {Xi[3] - Xp[3], Xi[7] - Xp[7], Xi[11] - Xp[11]};

        double Ia[MAT6_STRIDE];
        std::memcpy(Ia, IA_i, MAT6_STRIDE * sizeof(double));

        if ((dof > 0) && (d_i > 1.0e-15)) {
            math::mat66_rank1_downdate(Ia, U_i, U_i, d_i);
        }

        double pa[6];
        math::mat66_vec6(Ia, cb_i, pa);
        for (int k = 0; k < 6; ++k) {
            pa[k] += pA_i[k];
        }
        if ((dof > 0) && (d_i > 1.0e-15)) {
            const double scale = ubar_i / d_i;
            for (int k = 0; k < 6; ++k) {
                pa[k] += U_i[k] * scale;
            }
        }

        math::phi_similarity_acc(r, Ia, IA + (MAT6_STRIDE * p));

        double* pA_p = pA + (VEC6_STRIDE * p);
        pA_p[0] += pa[0] + (r[1] * pa[5]) - (r[2] * pa[4]);
        pA_p[1] += pa[1] + (r[2] * pa[3]) - (r[0] * pa[5]);
        pA_p[2] += pa[2] + (r[0] * pa[4]) - (r[1] * pa[3]);
        pA_p[3] += pa[3];
        pA_p[4] += pa[4];
        pA_p[5] += pa[5];
    }
}

// ---- realize_acceleration (ABA Pass 3) --------------------------------------

void RigidBodySystem::realize_acceleration(const double* gravity) {
    if (!ready) {
        throw std::runtime_error("realize_acceleration: call finalize() first");
    }

    const int32_t num_b = n_bodies;
    const int32_t* par = parent.data();
    const int32_t* tp = topo.data();
    const int32_t* jt = jtype.data();
    const double* jax = jaxis.data();
    const double* Xw = X_world.data();
    const double* cbias = c_bias.data();
    const double* U_ = aba_U.data();
    const double* d_ = aba_d.data();
    const double* ubar = aba_u_bar.data();
    const int32_t* q_sp = q_dof_start.data();

    double* A = A_GB.data();
    double* ud = udot.data();

    double a_base[6] = {};
    if (gravity != nullptr) {
        a_base[3] = -gravity[0];
        a_base[4] = -gravity[1];
        a_base[5] = -gravity[2];
    }

    for (int32_t idx = 0; idx < num_b; ++idx) {
        const int32_t i = tp[idx];
        const int32_t p = par[i];
        const int32_t dof = JOINT_DOF[jt[i]];

        double A_prop[6];
        if (p < 0) {
            math::copy6(a_base, A_prop);
        } else {
            const double* Xi = Xw + (XFORM_STRIDE * i);
            const double* Xp = Xw + (XFORM_STRIDE * p);
            const double r[3] = {Xi[3] - Xp[3], Xi[7] - Xp[7], Xi[11] - Xp[11]};
            math::phiT_apply_vel(r, A + (VEC6_STRIDE * p), A_prop);
        }
        for (int k = 0; k < 6; ++k) {
            A_prop[k] += cbias[(VEC6_STRIDE * i) + k];
        }

        const int32_t dof_d = q_sp[i]; // first DOF index for body i

        if ((dof > 0) && (d_[i] > 1.0e-15)) {
            const double* Ui = U_ + (VEC6_STRIDE * i);
            double UT_Ap = 0.0;
            for (int k = 0; k < 6; ++k) {
                UT_Ap += Ui[k] * A_prop[k];
            }
            const double udot_i = (ubar[i] - UT_Ap) / d_[i];
            ud[dof_d] = udot_i;

            double ax[3] = {jax[(3 * i)], jax[(3 * i) + 1], jax[(3 * i) + 2]};
            math::normalize3(ax);

            double* Ai = A + (VEC6_STRIDE * i);
            math::copy6(A_prop, Ai);
            switch (static_cast<JointType>(jt[i])) {
                case JointType::PIN:
                case JointType::FREE:
                    Ai[0] += ax[0] * udot_i;
                    Ai[1] += ax[1] * udot_i;
                    Ai[2] += ax[2] * udot_i;
                    break;
                case JointType::PRISMATIC:
                    Ai[3] += ax[0] * udot_i;
                    Ai[4] += ax[1] * udot_i;
                    Ai[5] += ax[2] * udot_i;
                    break;
                default:
                    break;
            }
        } else {
            // WELD or degenerate inertia: zero all DOFs for this body.
            const int32_t dof_end = q_sp[i + 1];
            for (int32_t d = dof_d; d < dof_end; ++d) {
                ud[d] = 0.0;
            }
            math::copy6(A_prop, A + (VEC6_STRIDE * i));
        }
    }
}

// ---- forward_kinematics -----------------------------------------------------

void RigidBodySystem::forward_kinematics() {
    if (!ready) {
        throw std::runtime_error("forward_kinematics: call finalize() first");
    }

    const int32_t num_b = n_bodies;
    const int32_t num_a = n_atoms;

    double* Xw = X_world.data();
    const double* Xr = X_ref.data();
    const int32_t* par = parent.data();
    const int32_t* tp = topo.data();
    const int32_t* jt = jtype.data();
    const double* jax = jaxis.data();
    const double* q_arr = q.data();
    const int32_t* q_sp = q_dof_start.data();

    // Pass 1: body transforms (serial, BFS order).
    double T_joint[16];
    double T_local[16];

    for (int32_t idx = 0; idx < num_b; ++idx) {
        const int32_t i = tp[idx];
        const int32_t p = par[i];

        // q_arr[q_sp[i]]: first (and in prototype only) DOF of body i.
        joint_transform(static_cast<JointType>(jt[i]), jax + (3 * i), q_arr[q_sp[i]], T_joint);

        math::xform_compose(T_joint, Xr + (XFORM_STRIDE * i), T_local);

        if (p < 0) {
            std::memcpy(Xw + (XFORM_STRIDE * i), T_local, XFORM_STRIDE * sizeof(double));
        } else {
            math::xform_compose(Xw + (XFORM_STRIDE * p), T_local, Xw + (XFORM_STRIDE * i));
        }
    }

    // Pass 2: atom scatter (vectorizable, O(n_atoms)).
    if (num_a > 0) {
        const int32_t* body_idx = ab.data();
        const double* stn = station.data();
        double* pw = pos_world.data();

#ifdef _OPENMP
#    pragma omp parallel for schedule(static) if (num_a > 4096)
#endif
        for (int32_t j = 0; j < num_a; ++j) {
            const int32_t b = body_idx[j];
            const double* Xb = Xw + (XFORM_STRIDE * b);
            const double* s = stn + (3 * j);
            double* pw_j = pw + (3 * j);
            pw_j[0] = (Xb[0] * s[0]) + (Xb[1] * s[1]) + (Xb[2] * s[2]) + Xb[3];
            pw_j[1] = (Xb[4] * s[0]) + (Xb[5] * s[1]) + (Xb[6] * s[2]) + Xb[7];
            pw_j[2] = (Xb[8] * s[0]) + (Xb[9] * s[1]) + (Xb[10] * s[2]) + Xb[11];
        }
    }

    // Pass 3: spatial inertia Mk_G (O(n_atoms) scatter-add).
    {
        double* Mk = Mk_G.data();
        for (int32_t i = 0; i < num_b; ++i) {
            std::memset(Mk + (MAT6_STRIDE * i), 0, MAT6_STRIDE * sizeof(double));
        }
    }

    if (num_a > 0) {
        const int32_t* body_idx = ab.data();
        const double* pw = pos_world.data();
        const double* amass_ = amass.data();
        double* Mk = Mk_G.data();

        for (int32_t j = 0; j < num_a; ++j) {
            const int32_t b = body_idx[j];
            const double* Xb = Xw + (XFORM_STRIDE * b);
            double c[3];
            c[0] = pw[(3 * j) + 0] - Xb[3];
            c[1] = pw[(3 * j) + 1] - Xb[7];
            c[2] = pw[(3 * j) + 2] - Xb[11];
            accumulate_point_inertia(c, amass_[j], Mk + (MAT6_STRIDE * b));
        }
    }
}

// ---- realize_velocity -------------------------------------------------------

void RigidBodySystem::realize_velocity() {
    if (!ready) {
        throw std::runtime_error("realize_velocity: call finalize() first");
    }

    const int32_t num_b = n_bodies;
    const int32_t* par = parent.data();
    const int32_t* tp = topo.data();
    const int32_t* jt = jtype.data();
    const double* jax = jaxis.data();
    const double* u_ = u.data();
    const double* Xw = X_world.data();
    const int32_t* q_sp = q_dof_start.data();

    double* V = V_GB.data();
    double* cbias = c_bias.data();

    for (int32_t idx = 0; idx < num_b; ++idx) {
        const int32_t i = tp[idx];
        const int32_t p = par[i];

        double V_parent[6] = {};
        if (p >= 0) {
            math::copy6(V + (VEC6_STRIDE * p), V_parent);
        }

        double r[3] = {};
        if (p >= 0) {
            const double* Xi = Xw + (XFORM_STRIDE * i);
            const double* Xp = Xw + (XFORM_STRIDE * p);
            r[0] = Xi[3] - Xp[3];
            r[1] = Xi[7] - Xp[7];
            r[2] = Xi[11] - Xp[11];
        }

        double V_shifted[6];
        math::phiT_apply_vel(r, V_parent, V_shifted);

        double ax[3] = {jax[(3 * i)], jax[(3 * i) + 1], jax[(3 * i) + 2]};
        math::normalize3(ax);

        double hu[6];
        // q_sp[i]: first DOF index for body i (prototype: exactly one DOF).
        h_mul_u(static_cast<JointType>(jt[i]), ax, u_[q_sp[i]], hu);

        double* Vi = V + (VEC6_STRIDE * i);
        for (int k = 0; k < 6; ++k) {
            Vi[k] = V_shifted[k] + hu[k];
        }

        math::spatial_vel_cross(Vi, hu, cbias + (VEC6_STRIDE * i));
    }
}

// ---- compute_kinetic_energy -------------------------------------------------

auto RigidBodySystem::compute_kinetic_energy() -> double {
    const int32_t num_a = n_atoms;
    if (num_a == 0) {
        return 0.0;
    }

    const int32_t* body_idx = ab.data();
    const double* pw = pos_world.data();
    const double* VGB = V_GB.data();
    const double* amass_ = amass.data();
    const double* Xw = X_world.data();

    double KE = 0.0;

#ifdef _OPENMP
#    pragma omp parallel for schedule(static) reduction(+ : KE) if (num_a > 4096)
#endif
    for (int32_t j = 0; j < num_a; ++j) {
        const int32_t b = body_idx[j];
        const double* Vb = VGB + (VEC6_STRIDE * b);
        const double* Xb = Xw + (XFORM_STRIDE * b);

        const double ox = Vb[0], oy = Vb[1], oz = Vb[2];
        const double vx = Vb[3], vy = Vb[4], vz = Vb[5];

        const double sx = pw[(3 * j) + 0] - Xb[3];
        const double sy = pw[(3 * j) + 1] - Xb[7];
        const double sz = pw[(3 * j) + 2] - Xb[11];

        const double vax = vx + (oy * sz) - (oz * sy);
        const double vay = vy + (oz * sx) - (ox * sz);
        const double vaz = vz + (ox * sy) - (oy * sx);

        KE += amass_[j] * ((vax * vax) + (vay * vay) + (vaz * vaz));
    }
    return 0.5 * KE;
}

// ---- compute_M_diagonal -----------------------------------------------------

auto RigidBodySystem::compute_M_diagonal() -> std::vector<double> {
    const int32_t num_b = n_bodies;
    const int32_t num_a = n_atoms;

    for (int32_t i = 0; i < num_b; ++i) {
        const int32_t p = parent[i];
        if (p == i) {
            throw std::runtime_error("compute_M_diagonal: self-loop at body " + std::to_string(i));
        }
        if (p >= num_b) {
            throw std::runtime_error("compute_M_diagonal: invalid parent " + std::to_string(p) + " for body "
                                     + std::to_string(i));
        }
    }

    std::vector<double> M_body(static_cast<std::size_t>(num_b), 0.0);
    for (int32_t j = 0; j < num_a; ++j) {
        const int32_t b = ab[j];
        if ((b < 0) || (b >= num_b)) {
            throw std::runtime_error("compute_M_diagonal: invalid ab[" + std::to_string(j)
                                     + "] = " + std::to_string(b));
        }
        M_body[static_cast<std::size_t>(b)] += amass[j];
    }

    std::vector<double> M_eff(M_body);
    for (int32_t idx = num_b - 1; idx >= 0; --idx) {
        const int32_t i = topo[idx];
        const int32_t p = parent[i];
        if (p >= 0) {
            M_eff[static_cast<std::size_t>(p)] += M_eff[static_cast<std::size_t>(i)];
        }
    }
    return M_eff;
}

// ---- sample_velocities -------------------------------------------------------

void RigidBodySystem::sample_velocities(double T_K, std::uint64_t rng_seed) {
    const int32_t num_b = n_bodies;
    const double RT = R_KJ_PER_MOLK * T_K;

    const std::vector<double> M_eff = compute_M_diagonal();

    std::mt19937_64 rng((rng_seed == 0u) ? std::random_device{}() : rng_seed);
    std::normal_distribution<double> gauss(0.0, 1.0);

    const int32_t* q_sp = q_dof_start.data();
    for (int32_t i = 0; i < num_b; ++i) {
        const int32_t dof_s = q_sp[i];
        const int32_t dof_e = q_sp[i + 1];
        for (int32_t d = dof_s; d < dof_e; ++d) {
            if (M_eff[static_cast<std::size_t>(i)] > 0.0) {
                u[static_cast<std::size_t>(d)] =
                    gauss(rng) * std::sqrt(RT / M_eff[static_cast<std::size_t>(i)]);
            } else {
                u[static_cast<std::size_t>(d)] = 0.0;
            }
        }
    }
    std::fill(udot.begin(), udot.begin() + n_q, 0.0);
}

// ---- velocity_verlet_step ---------------------------------------------------

auto RigidBodySystem::velocity_verlet_step(double dt) -> double {
    const int32_t num_b = n_bodies;
    double* q_ = q.data();
    double* u_ = u.data();
    double* ud_ = udot.data();
    const int32_t* q_sp = q_dof_start.data();

    const double half_dt = 0.5 * dt;

    for (int32_t i = 0; i < num_b; ++i) {
        const int32_t dof_s = q_sp[i];
        const int32_t dof_e = q_sp[i + 1];
        for (int32_t d = dof_s; d < dof_e; ++d) {
            const double u_half = u_[d] + (half_dt * ud_[d]);
            u_[d] = u_half;
            q_[d] += dt * u_half;
        }
    }

    forward_kinematics();

#if !NDEBUG
    {
        const int32_t iters = enforce_constraints(SHAKE_MAX_ITER, SHAKE_TOL);
        if (iters == SHAKE_MAX_ITER) {
            std::fprintf(stderr, "[VV] position SHAKE hit max_iter=%d without converging\n", SHAKE_MAX_ITER);
        }
    }
#else
    enforce_constraints(SHAKE_MAX_ITER, SHAKE_TOL);
#endif

    realize_velocity();

#if !NDEBUG
    {
        const int32_t iters = enforce_velocity_constraints(SHAKE_MAX_ITER, SHAKE_TOL);
        if (iters == SHAKE_MAX_ITER) {
            std::fprintf(stderr,
                         "[VV] velocity SHAKE (RATTLE) hit max_iter=%d without converging\n",
                         SHAKE_MAX_ITER);
        }
    }
#else
    enforce_velocity_constraints(SHAKE_MAX_ITER, SHAKE_TOL);
#endif

    compute_atom_forces_openmm();
    scatter_atom_forces();
    project_forces_to_generalized();
    realize_articulated_body_inertia();
    realize_acceleration();

    for (int32_t i = 0; i < num_b; ++i) {
        const int32_t dof_s = q_sp[i];
        const int32_t dof_e = q_sp[i + 1];
        for (int32_t d = dof_s; d < dof_e; ++d) {
            u_[d] += half_dt * ud_[d];
        }
    }

    realize_velocity();

#if !NDEBUG
    {
        const int32_t iters = enforce_velocity_constraints(SHAKE_MAX_ITER, SHAKE_TOL);
        if (iters == SHAKE_MAX_ITER) {
            std::fprintf(stderr,
                         "[VV] RATTLE second half hit max_iter=%d without converging\n",
                         SHAKE_MAX_ITER);
        }
    }
#else
    enforce_velocity_constraints(SHAKE_MAX_ITER, SHAKE_TOL);
#endif

    return compute_kinetic_energy();
}

// ---- summary ----------------------------------------------------------------

void RigidBodySystem::summary() const {
    const int32_t num_b = n_bodies;
    std::printf("------------------------------------------------------------\n");
    std::printf("  RigidBodySystem | %d bodies | %d atoms | %d constraints"
                " | %d q-DOFs\n",
                num_b,
                n_atoms,
                n_constraints,
                n_q);
    std::printf("  root_welded = %s\n", root_welded ? "true" : "false");
    std::printf("------------------------------------------------------------\n");
    std::printf("  %4s  %-14s  %6s  %-10s  %-22s  %4s  %s\n",
                "idx",
                "name",
                "parent",
                "joint",
                "axis",
                "dof0",
                "q[dof0]");
    const int32_t limit = std::min(num_b, 20);
    for (int32_t i = 0; i < limit; ++i) {
        const double* ax = jaxis.data() + (3 * i);
        const int32_t d0 = q_dof_start[static_cast<std::size_t>(i)];
        const double q0_v = (d0 < n_q) ? q[static_cast<std::size_t>(d0)] : 0.0;
        std::printf("  %4d  %-14.14s  %6d  %-10s  [%+.2f %+.2f %+.2f]  %4d  %.3f\n",
                    i,
                    bname[static_cast<std::size_t>(i)].c_str(),
                    parent[static_cast<std::size_t>(i)],
                    JTYPE_NAME[static_cast<std::size_t>(jtype[static_cast<std::size_t>(i)])].data(),
                    ax[0],
                    ax[1],
                    ax[2],
                    d0,
                    q0_v);
    }
    if (num_b > 20) {
        std::printf("  ... %d more bodies ...\n", num_b - 20);
    }
    std::printf("------------------------------------------------------------\n");
}

// ---- compute_atom_jacobian --------------------------------------------------

void RigidBodySystem::compute_atom_jacobian(int32_t atom_idx, SparseJac& jac) {
    jac.clear();

    const int32_t b0 = ab[atom_idx];
    const double* pos = pos_world.data() + (3 * atom_idx);
    const int32_t* q_sp = q_dof_start.data();

    int32_t cur = b0;
    while (cur >= 0) {
        const int32_t dof = JOINT_DOF[jtype[cur]];
        if (dof > 0) {
            const int32_t p = parent[cur];
            const double* R_par = (p >= 0) ? (X_world.data() + (XFORM_STRIDE * p)) : nullptr;

            double ax_local[3] = {jaxis[(3 * cur)], jaxis[(3 * cur) + 1], jaxis[(3 * cur) + 2]};
            math::normalize3(ax_local);

            double ax_w[3];
            if (R_par != nullptr) {
                ax_w[0] = (R_par[0] * ax_local[0]) + (R_par[1] * ax_local[1]) + (R_par[2] * ax_local[2]);
                ax_w[1] = (R_par[4] * ax_local[0]) + (R_par[5] * ax_local[1]) + (R_par[6] * ax_local[2]);
                ax_w[2] = (R_par[8] * ax_local[0]) + (R_par[9] * ax_local[1]) + (R_par[10] * ax_local[2]);
            } else {
                ax_w[0] = ax_local[0];
                ax_w[1] = ax_local[1];
                ax_w[2] = ax_local[2];
            }
            math::normalize3(ax_w);

            const double* Xc = X_world.data() + (XFORM_STRIDE * cur);
            const double o[3] = {Xc[3], Xc[7], Xc[11]};

            JacEntry e;
            e.body = cur;
            const JointType jt = static_cast<JointType>(jtype[cur]);
            if ((jt == JointType::PIN) || (jt == JointType::FREE)) {
                double dr[3] = {pos[0] - o[0], pos[1] - o[1], pos[2] - o[2]};
                math::cross3(ax_w, dr, e.dpos.data());
            } else {
                e.dpos[0] = ax_w[0];
                e.dpos[1] = ax_w[1];
                e.dpos[2] = ax_w[2];
            }
            jac.push_back(e);
        }
        cur = parent[cur];
    }
    (void)q_sp; // q_sp used in callers; suppress unused warning
}

// ---- atom_velocity ----------------------------------------------------------

void RigidBodySystem::atom_velocity(int32_t atom_idx, double* v_out) noexcept {
    const int32_t b = ab[atom_idx];
    const double* Vb = V_GB.data() + (VEC6_STRIDE * b);
    const double* Xb = X_world.data() + (XFORM_STRIDE * b);
    const double* pw = pos_world.data() + (3 * atom_idx);

    const double sx = pw[0] - Xb[3];
    const double sy = pw[1] - Xb[7];
    const double sz = pw[2] - Xb[11];

    const double ox = Vb[0], oy = Vb[1], oz = Vb[2];
    const double vx = Vb[3], vy = Vb[4], vz = Vb[5];

    v_out[0] = vx + (oy * sz) - (oz * sy);
    v_out[1] = vy + (oz * sx) - (ox * sz);
    v_out[2] = vz + (ox * sy) - (oy * sx);
}

// ---- h_col ------------------------------------------------------------------

void RigidBodySystem::h_col(JointType jt, const double* ax_norm, double* out) noexcept {
    math::zero6(out);
    switch (jt) {
        case JointType::PIN:
        case JointType::FREE:
            out[0] = ax_norm[0];
            out[1] = ax_norm[1];
            out[2] = ax_norm[2];
            break;
        case JointType::PRISMATIC:
            out[3] = ax_norm[0];
            out[4] = ax_norm[1];
            out[5] = ax_norm[2];
            break;
        case JointType::WELD:
        default:
            break;
    }
}

// ---- h_T_f ------------------------------------------------------------------

auto RigidBodySystem::h_T_f(JointType jt, const double* ax_norm, const double* F6) noexcept -> double {
    switch (jt) {
        case JointType::PIN:
        case JointType::FREE:
            return (ax_norm[0] * F6[0]) + (ax_norm[1] * F6[1]) + (ax_norm[2] * F6[2]);
        case JointType::PRISMATIC:
            return (ax_norm[0] * F6[3]) + (ax_norm[1] * F6[4]) + (ax_norm[2] * F6[5]);
        case JointType::WELD:
        default:
            return 0.0;
    }
}

// ---- h_mul_u ----------------------------------------------------------------

void RigidBodySystem::h_mul_u(JointType jt, const double* ax_norm, double u_val, double* h_u) noexcept {
    math::zero6(h_u);
    switch (jt) {
        case JointType::PIN:
        case JointType::FREE:
            h_u[0] = ax_norm[0] * u_val;
            h_u[1] = ax_norm[1] * u_val;
            h_u[2] = ax_norm[2] * u_val;
            break;
        case JointType::PRISMATIC:
            h_u[3] = ax_norm[0] * u_val;
            h_u[4] = ax_norm[1] * u_val;
            h_u[5] = ax_norm[2] * u_val;
            break;
        case JointType::WELD:
        default:
            break;
    }
}

// ---- accumulate_point_inertia -----------------------------------------------

void RigidBodySystem::accumulate_point_inertia(const double* c, double m, double* Mk) noexcept {
    const double cx = c[0], cy = c[1], cz = c[2];
    const double c2 = (cx * cx) + (cy * cy) + (cz * cz);
    const double m_c2 = m * c2;

    Mk[0] += m_c2 - (m * cx * cx);
    Mk[1] += -(m * cx * cy);
    Mk[2] += -(m * cx * cz);
    Mk[6] += -(m * cy * cx);
    Mk[7] += m_c2 - (m * cy * cy);
    Mk[8] += -(m * cy * cz);
    Mk[12] += -(m * cz * cx);
    Mk[13] += -(m * cz * cy);
    Mk[14] += m_c2 - (m * cz * cz);

    Mk[4] += -(m * cz);
    Mk[5] += m * cy;
    Mk[9] += m * cz;
    Mk[11] += -(m * cx);
    Mk[15] += -(m * cy);
    Mk[16] += m * cx;

    Mk[19] += m * cz;
    Mk[20] += -(m * cy);
    Mk[24] += -(m * cz);
    Mk[26] += m * cx;
    Mk[30] += m * cy;
    Mk[31] += -(m * cx);

    Mk[21] += m;
    Mk[28] += m;
    Mk[35] += m;
}

// ---- joint_transform --------------------------------------------------------

void RigidBodySystem::joint_transform(JointType jt, const double* axis, double q_val, double* out) noexcept {
    double ax[3] = {axis[0], axis[1], axis[2]};
    math::normalize3(ax);

    switch (jt) {
        case JointType::WELD:
            math::xform_identity(out);
            break;
        case JointType::PIN:
        case JointType::FREE: {
            double R[9];
            math::rodrigues(ax, q_val, R);
            const double zero3[3] = {0.0, 0.0, 0.0};
            math::xform_from_Rt(R, zero3, out);
            break;
        }
        case JointType::PRISMATIC: {
            const double t[3] = {ax[0] * q_val, ax[1] * q_val, ax[2] * q_val};
            math::xform_translation(t, out);
            break;
        }
    }
}

} // namespace rbs