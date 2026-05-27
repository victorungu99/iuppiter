#pragma once
// rbs_math.h -- Zero-overhead spatial math primitives.
//
// All functions are:
//   - inline + constexpr where possible
//   - noexcept
//   - restrict-annotated on output pointers
//   - branch-free (no early exits in hot kernels)
//   - suitable for autovectorization
//
// Conventions:
//   Vectors: double[3], passed as raw pointers.
//   3x3 matrices: double[9], row-major: M[3*r + c].
//   4x4 transforms: double[16], row-major: X[4*r + c].
//   6-vectors: double[6], [omega_x, omega_y, omega_z, v_x, v_y, v_z].
//   6x6 matrices: double[36], row-major: M[6*r + c].
//
// Transforms: X_AB converts coordinates FROM B TO A.
//   p_A = R_AB @ p_B + t_AB
//   X[0..11] = rows 0..2, cols 0..3 (R in cols 0..2, t in col 3).
//   X[12..15] = row 3 = [0, 0, 0, 1], never written after init.

#include <cassert>
#include <cmath>

namespace rbs { namespace math {

// ---- 3-vector primitives ----------------------------------------------------

inline void zero3(double* __restrict__ v) noexcept {
    v[0] = 0.0;
    v[1] = 0.0;
    v[2] = 0.0;
}

inline void copy3(const double* __restrict__ src, double* __restrict__ dst) noexcept {
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
}

inline double dot3(const double* __restrict__ a, const double* __restrict__ b) noexcept {
    return (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);
}

// out = a x b
inline void
cross3(const double* __restrict__ a, const double* __restrict__ b, double* __restrict__ out) noexcept {
    out[0] = (a[1] * b[2]) - (a[2] * b[1]);
    out[1] = (a[2] * b[0]) - (a[0] * b[2]);
    out[2] = (a[0] * b[1]) - (a[1] * b[0]);
}

// out = a + b
inline void
add3(const double* __restrict__ a, const double* __restrict__ b, double* __restrict__ out) noexcept {
    out[0] = a[0] + b[0];
    out[1] = a[1] + b[1];
    out[2] = a[2] + b[2];
}

// out = a - b
inline void
sub3(const double* __restrict__ a, const double* __restrict__ b, double* __restrict__ out) noexcept {
    out[0] = a[0] - b[0];
    out[1] = a[1] - b[1];
    out[2] = a[2] - b[2];
}

// out += s * a
inline void axpy3(double s, const double* __restrict__ a, double* __restrict__ out) noexcept {
    out[0] += s * a[0];
    out[1] += s * a[1];
    out[2] += s * a[2];
}

// Normalize in-place. Returns original norm.
// Adds epsilon to avoid division-by-zero (matches Python prototype behavior).
inline double normalize3(double* __restrict__ v) noexcept {
    double n = std::sqrt((v[0] * v[0]) + (v[1] * v[1]) + (v[2] * v[2]));
    double inv = 1.0 / (n + 1.0e-15);
    v[0] *= inv;
    v[1] *= inv;
    v[2] *= inv;
    return n;
}

// Normalize src -> dst. src unchanged.
inline void normalized3(const double* __restrict__ src, double* __restrict__ dst) noexcept {
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
    normalize3(dst);
}

// ---- 3x3 matrix primitives (row-major, index M[3*r+c]) ---------------------

inline void zero33(double* __restrict__ M) noexcept {
    for (int k = 0; k < 9; ++k) {
        M[k] = 0.0;
    }
}

inline void eye33(double* __restrict__ M) noexcept {
    for (int k = 0; k < 9; ++k) {
        M[k] = 0.0;
    }
    M[0] = M[4] = M[8] = 1.0;
}

// out = A @ B (3x3 @ 3x3 -> 3x3)
inline void
mat33_mul(const double* __restrict__ A, const double* __restrict__ B, double* __restrict__ out) noexcept {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[(3 * r) + c] =
                (A[(3 * r) + 0] * B[0 + c]) + (A[(3 * r) + 1] * B[3 + c]) + (A[(3 * r) + 2] * B[6 + c]);
        }
    }
}

// out = A @ v (3x3 @ 3-vector -> 3-vector)
inline void
mat33_vec3(const double* __restrict__ A, const double* __restrict__ v, double* __restrict__ out) noexcept {
    out[0] = (A[0] * v[0]) + (A[1] * v[1]) + (A[2] * v[2]);
    out[1] = (A[3] * v[0]) + (A[4] * v[1]) + (A[5] * v[2]);
    out[2] = (A[6] * v[0]) + (A[7] * v[1]) + (A[8] * v[2]);
}

// out += A @ v
inline void mat33_vec3_acc(const double* __restrict__ A,
                           const double* __restrict__ v,
                           double* __restrict__ out) noexcept {
    out[0] += (A[0] * v[0]) + (A[1] * v[1]) + (A[2] * v[2]);
    out[1] += (A[3] * v[0]) + (A[4] * v[1]) + (A[5] * v[2]);
    out[2] += (A[6] * v[0]) + (A[7] * v[1]) + (A[8] * v[2]);
}

// out = A^T @ v
inline void
mat33T_vec3(const double* __restrict__ A, const double* __restrict__ v, double* __restrict__ out) noexcept {
    out[0] = (A[0] * v[0]) + (A[3] * v[1]) + (A[6] * v[2]);
    out[1] = (A[1] * v[0]) + (A[4] * v[1]) + (A[7] * v[2]);
    out[2] = (A[2] * v[0]) + (A[5] * v[1]) + (A[8] * v[2]);
}

// Rodrigues rotation matrix: axis (need not be unit), angle theta.
// R is written into out[9] (row-major 3x3).
// Uses: R = I + sin(t)*K + (1-cos(t))*K^2  where K = skew(axis/|axis|).
inline void rodrigues(const double* __restrict__ axis, double theta, double* __restrict__ out) noexcept {
    double ax[3] = {axis[0], axis[1], axis[2]};
    normalize3(ax);
    double s = std::sin(theta);
    double c = std::cos(theta);
    double omc = 1.0 - c;
    double x = ax[0], y = ax[1], z = ax[2];
    out[0] = c + x * x * omc;
    out[1] = x * y * omc - z * s;
    out[2] = x * z * omc + y * s;
    out[3] = y * x * omc + z * s;
    out[4] = c + y * y * omc;
    out[5] = y * z * omc - x * s;
    out[6] = z * x * omc - y * s;
    out[7] = z * y * omc + x * s;
    out[8] = c + z * z * omc;
}

// ---- 4x4 SE(3) transform primitives (row-major, 16 doubles) ----------------
// Layout: X[4*r + c], r,c in [0,3].
// Row 3 is always [0, 0, 0, 1]; callers must not read it for computed results.
// R = X[0..8] with stride 4;  t = X[3], X[7], X[11].

inline void xform_identity(double* __restrict__ X) noexcept {
    for (int k = 0; k < 16; ++k) {
        X[k] = 0.0;
    }
    X[0] = X[5] = X[10] = X[15] = 1.0;
}

// Extract rotation R (3x3 row-major) from 4x4 transform.
inline void xform_get_R(const double* __restrict__ X, double* __restrict__ R) noexcept {
    R[0] = X[0];
    R[1] = X[1];
    R[2] = X[2];
    R[3] = X[4];
    R[4] = X[5];
    R[5] = X[6];
    R[6] = X[8];
    R[7] = X[9];
    R[8] = X[10];
}

// Extract translation t (3-vector) from 4x4 transform.
inline void xform_get_t(const double* __restrict__ X, double* __restrict__ t) noexcept {
    t[0] = X[3];
    t[1] = X[7];
    t[2] = X[11];
}

// Build 4x4 SE(3) from rotation R (row-major 3x3) and translation t (3-vector).
inline void
xform_from_Rt(const double* __restrict__ R, const double* __restrict__ t, double* __restrict__ X) noexcept {
    X[0] = R[0];
    X[1] = R[1];
    X[2] = R[2];
    X[3] = t[0];
    X[4] = R[3];
    X[5] = R[4];
    X[6] = R[5];
    X[7] = t[1];
    X[8] = R[6];
    X[9] = R[7];
    X[10] = R[8];
    X[11] = t[2];
    X[12] = 0.0;
    X[13] = 0.0;
    X[14] = 0.0;
    X[15] = 1.0;
}

// Pure-translation 4x4 (R = I).
inline void xform_translation(const double* __restrict__ t, double* __restrict__ X) noexcept {
    xform_identity(X);
    X[3] = t[0];
    X[7] = t[1];
    X[11] = t[2];
}

// out = A @ B where both are SE(3) 4x4 transforms.
// Only top 3 rows of out are computed (row 3 stays [0,0,0,1]).
// A and B must not alias out.
inline void
xform_compose(const double* __restrict__ A, const double* __restrict__ B, double* __restrict__ out) noexcept {
    // R_out = R_A @ R_B
    // t_out = R_A @ t_B + t_A
    for (int r = 0; r < 3; ++r) {
        const double* Arow = A + 4 * r;
        out[4 * r + 0] = Arow[0] * B[0] + Arow[1] * B[4] + Arow[2] * B[8];
        out[4 * r + 1] = Arow[0] * B[1] + Arow[1] * B[5] + Arow[2] * B[9];
        out[4 * r + 2] = Arow[0] * B[2] + Arow[1] * B[6] + Arow[2] * B[10];
        out[4 * r + 3] = Arow[0] * B[3] + Arow[1] * B[7] + Arow[2] * B[11] + Arow[3];
    }
    out[12] = 0.0;
    out[13] = 0.0;
    out[14] = 0.0;
    out[15] = 1.0;
}

// Transform a point: p_out = R @ p_in + t  (from 4x4 transform X).
inline void xform_apply_pt(const double* __restrict__ X,
                           const double* __restrict__ p,
                           double* __restrict__ out) noexcept {
    out[0] = X[0] * p[0] + X[1] * p[1] + X[2] * p[2] + X[3];
    out[1] = X[4] * p[0] + X[5] * p[1] + X[6] * p[2] + X[7];
    out[2] = X[8] * p[0] + X[9] * p[1] + X[10] * p[2] + X[11];
}

// ---- 6-vector primitives (spatial [omega; v]) --------------------------------

inline void zero6(double* __restrict__ v) noexcept {
    for (int k = 0; k < 6; ++k) {
        v[k] = 0.0;
    }
}

inline void copy6(const double* __restrict__ src, double* __restrict__ dst) noexcept {
    for (int k = 0; k < 6; ++k) {
        dst[k] = src[k];
    }
}

inline void add6_inplace(const double* __restrict__ a, double* __restrict__ acc) noexcept {
    for (int k = 0; k < 6; ++k) {
        acc[k] += a[k];
    }
}

inline void axpy6(double s, const double* __restrict__ a, double* __restrict__ out) noexcept {
    for (int k = 0; k < 6; ++k) {
        out[k] += s * a[k];
    }
}

// ---- Spatial (Featherstone) vector operations --------------------------------
//
// Spatial vector layout: [omega_x, omega_y, omega_z, v_x, v_y, v_z]
// Phi(r) = [[I, rx], [0, I]]  (inward force shift)
// Phi^T(r) = [[I, 0], [-rx, I]]  (outward velocity shift)
// r = t_GB[child] - t_GB[parent] in Ground frame.

// Phi(r) applied to a spatial force f = [tau, force]:
//   result = [tau + r x force;  force]
inline void phi_apply_force(const double* __restrict__ r,
                            const double* __restrict__ f,
                            double* __restrict__ out) noexcept {
    // tau_out = tau + r x force
    out[0] = f[0] + (r[1] * f[5] - r[2] * f[4]);
    out[1] = f[1] + (r[2] * f[3] - r[0] * f[5]);
    out[2] = f[2] + (r[0] * f[4] - r[1] * f[3]);
    // force unchanged
    out[3] = f[3];
    out[4] = f[4];
    out[5] = f[5];
}

// Phi^T(r) applied to a spatial velocity v = [omega, v_lin]:
//   result = [omega;  v_lin - r x omega]
inline void phiT_apply_vel(const double* __restrict__ r,
                           const double* __restrict__ v,
                           double* __restrict__ out) noexcept {
    out[0] = v[0];
    out[1] = v[1];
    out[2] = v[2];
    // v_out = v_lin - r x omega
    out[3] = v[3] - (r[1] * v[2] - r[2] * v[1]);
    out[4] = v[4] - (r[2] * v[0] - r[0] * v[2]);
    out[5] = v[5] - (r[0] * v[1] - r[1] * v[0]);
}

// Spatial velocity cross product: crm(v) * w  (Featherstone 2.29)
// v = [omega; v_lin], w = [w_ang; w_lin]
// result = [omega x w_ang;  v_lin x w_ang + omega x w_lin]
inline void spatial_vel_cross(const double* __restrict__ v,
                              const double* __restrict__ w,
                              double* __restrict__ out) noexcept {
    const double ox = v[0], oy = v[1], oz = v[2];
    const double vx = v[3], vy = v[4], vz = v[5];
    const double wx = w[0], wy = w[1], wz = w[2];
    const double fx = w[3], fy = w[4], fz = w[5];
    out[0] = oy * wz - oz * wy;
    out[1] = oz * wx - ox * wz;
    out[2] = ox * wy - oy * wx;
    out[3] = vy * wz - vz * wy + oy * fz - oz * fy;
    out[4] = vz * wx - vx * wz + oz * fx - ox * fz;
    out[5] = vx * wy - vy * wx + ox * fy - oy * fx;
}

// Spatial force cross product: crf(v) * f  (Featherstone 2.32)
// result = [omega x f_ang + v_lin x f_lin;  omega x f_lin]
inline void spatial_force_cross(const double* __restrict__ v,
                                const double* __restrict__ f,
                                double* __restrict__ out) noexcept {
    const double ox = v[0], oy = v[1], oz = v[2];
    const double vx = v[3], vy = v[4], vz = v[5];
    const double tx = f[0], ty = f[1], tz = f[2];
    const double fx = f[3], fy = f[4], fz = f[5];
    out[0] = oy * tz - oz * ty + vy * fz - vz * fy;
    out[1] = oz * tx - ox * tz + vz * fx - vx * fz;
    out[2] = ox * ty - oy * tx + vx * fy - vy * fx;
    out[3] = oy * fz - oz * fy;
    out[4] = oz * fx - ox * fz;
    out[5] = ox * fy - oy * fx;
}

// ---- 6x6 spatial inertia operations -----------------------------------------
// M[36]: row-major 6x6. Indexed M[6*r + c].

inline void zero66(double* __restrict__ M) noexcept {
    for (int k = 0; k < 36; ++k) {
        M[k] = 0.0;
    }
}

inline void copy66(const double* __restrict__ src, double* __restrict__ dst) noexcept {
    for (int k = 0; k < 36; ++k) {
        dst[k] = src[k];
    }
}

inline void add66_inplace(const double* __restrict__ src, double* __restrict__ dst) noexcept {
    for (int k = 0; k < 36; ++k) {
        dst[k] += src[k];
    }
}

// out = M @ v  (6x6 @ 6-vector -> 6-vector)
inline void
mat66_vec6(const double* __restrict__ M, const double* __restrict__ v, double* __restrict__ out) noexcept {
    for (int r = 0; r < 6; ++r) {
        const double* row = M + 6 * r;
        out[r] =
            row[0] * v[0] + row[1] * v[1] + row[2] * v[2] + row[3] * v[3] + row[4] * v[4] + row[5] * v[5];
    }
}

// M -= (a outer b) / d   i.e. rank-1 downdate: M[r][c] -= a[r]*b[c]/d
inline void mat66_rank1_downdate(double* __restrict__ M,
                                 const double* __restrict__ a,
                                 const double* __restrict__ b,
                                 double d) noexcept {
    double inv_d = 1.0 / d;
    for (int r = 0; r < 6; ++r) {
        double ar = a[r] * inv_d;
        for (int c = 0; c < 6; ++c) {
            M[6 * r + c] -= ar * b[c];
        }
    }
}

// Compute:   dst += Phi(r) @ Ia @ Phi(r)^T
// where Ia is 6x6 and r is a 3-vector.
//
// Phi  = [[I, rx], [0, I]]
// Phi^T= [[I, 0], [-rx, I]]
//
// With 3x3 block decomposition of Ia:
//   Ia = [[A, B], [C, D]]
//
// Phi @ Ia = [[A + rx@C, B + rx@D], [C, D]]
// result   = [[A + rx@C - (B+rx@D)@rx, B+rx@D],
//             [C - D@rx,                D     ]]
//
// 3x3 block operations: ~10 mat-mat multiplies + additions.
// All stored row-major; inlined for the compiler.
inline void phi_similarity_acc(const double* __restrict__ r,
                               const double* __restrict__ Ia,
                               double* __restrict__ dst) noexcept {
    // r x = [ 0, -rz, ry; rz, 0, -rx; -ry, rx, 0]
    const double rx = r[0], ry = r[1], rz = r[2];

    // Extract 3x3 blocks of Ia (row-major stride 6)
    // A = Ia[0:3, 0:3], B = Ia[0:3, 3:6]
    // C = Ia[3:6, 0:3], D = Ia[3:6, 3:6]
    auto IA = [&](int R, int C) -> double {
        return Ia[6 * R + C];
    };

    // Compute rxC = skew(r) @ C  (3x3)
    // skew(r) @ M: row i of result = [cross(e_i_of_skew, col_j_of_M)]
    // Explicitly: rxC[r][c] = skew_row_r . C_col_c
    // skew rows: [0,-rz,ry], [rz,0,-rx], [-ry,rx,0]
    double rxC[9], rxD[9];
    for (int c = 0; c < 3; ++c) {
        rxC[0 * 3 + c] = 0 * IA(3, c) - rz * IA(4, c) + ry * IA(5, c);
        rxC[1 * 3 + c] = rz * IA(3, c) + 0 * IA(4, c) - rx * IA(5, c);
        rxC[2 * 3 + c] = -ry * IA(3, c) + rx * IA(4, c) + 0 * IA(5, c);
        rxD[0 * 3 + c] = 0 * IA(3, 3 + c) - rz * IA(4, 3 + c) + ry * IA(5, 3 + c);
        rxD[1 * 3 + c] = rz * IA(3, 3 + c) + 0 * IA(4, 3 + c) - rx * IA(5, 3 + c);
        rxD[2 * 3 + c] = -ry * IA(3, 3 + c) + rx * IA(4, 3 + c) + 0 * IA(5, 3 + c);
    }

    // BplusRxD = B + rxD  (3x3)
    double BpRxD[9];
    for (int k = 0; k < 3; ++k) {
        for (int c = 0; c < 3; ++c) {
            BpRxD[3 * k + c] = IA(k, 3 + c) + rxD[3 * k + c];
        }
    }

    // BpRxD @ rx:  (3x3) @ skew(r)
    // M @ skew(r): col c of result = M @ skew_col_c
    // skew cols: [0, rz, -ry], [-rz, 0, rx], [ry, -rx, 0]
    double BpRxD_rx[9];
    for (int row = 0; row < 3; ++row) {
        BpRxD_rx[3 * row + 0] = BpRxD[3 * row + 1] * rz - BpRxD[3 * row + 2] * ry;
        BpRxD_rx[3 * row + 1] = -BpRxD[3 * row + 0] * rz + BpRxD[3 * row + 2] * rx;
        BpRxD_rx[3 * row + 2] = BpRxD[3 * row + 0] * ry - BpRxD[3 * row + 1] * rx;
    }

    // D @ rx (lower-left correction: C - D@rx)
    double Drx[9];
    for (int row = 0; row < 3; ++row) {
        Drx[3 * row + 0] = IA(3 + row, 4) * rz - IA(3 + row, 5) * ry;
        Drx[3 * row + 1] = -IA(3 + row, 3) * rz + IA(3 + row, 5) * rx;
        Drx[3 * row + 2] = IA(3 + row, 3) * ry - IA(3 + row, 4) * rx;
    }

    // Accumulate into dst (6x6)
    // Top-left (0:3, 0:3):  A + rxC - BpRxD_rx
    for (int rr = 0; rr < 3; ++rr) {
        for (int c = 0; c < 3; ++c) {
            dst[6 * rr + c] += IA(rr, c) + rxC[3 * rr + c] - BpRxD_rx[3 * rr + c];
        }
    }

    // Top-right (0:3, 3:6): B + rxD = BpRxD
    for (int rr = 0; rr < 3; ++rr) {
        for (int c = 0; c < 3; ++c) {
            dst[6 * rr + 3 + c] += BpRxD[3 * rr + c];
        }
    }

    // Bot-left (3:6, 0:3): C - D@rx
    for (int rr = 0; rr < 3; ++rr) {
        for (int c = 0; c < 3; ++c) {
            dst[6 * (3 + rr) + c] += IA(3 + rr, c) - Drx[3 * rr + c];
        }
    }

    // Bot-right (3:6, 3:6): D
    for (int rr = 0; rr < 3; ++rr) {
        for (int c = 0; c < 3; ++c) {
            dst[6 * (3 + rr) + 3 + c] += IA(3 + rr, 3 + c);
        }
    }
}

}} // namespace rbs::math
