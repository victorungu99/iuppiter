#pragma once
// rbs_types.h -- JointType enum, DOF table, tuning constants
// C++17. No external dependencies.
//
// Precision policy:
//   All kinematics / dynamics quantities use double.
//   OpenMM interfaces in double. float is not used anywhere in this module.

#include <array>
#include <cstdint>
#include <string_view>

// ---- Joint taxonomy ---------------------------------------------------------
// Values are indices into JOINT_DOF[]; keep in sync.
enum class JointType : std::uint8_t {
    WELD = 0,      // 0 DOF -- rigid weld
    PIN = 1,       // 1 DOF revolute (rotation about fixed axis)
    PRISMATIC = 2, // 1 DOF prismatic (translation along fixed axis)
    FREE = 3,      // 6 DOF floating base
                   // PROTOTYPE: q/u are scalars (rotation about axis).
                   // Production: q = 7-vector (unit quaternion + xyz),
                   //             u = 6D spatial velocity.
};

// Number of generalized coordinates per joint type.
// Indexed by int(JointType).
inline constexpr std::array JOINT_DOF = {std::int32_t{0}, 1, 1, 6};
inline constexpr std::array<std::string_view, 4> JTYPE_NAME = {"WELD", "PIN", "PRISMATIC", "FREE"};

// Compiled out with -DNDEBUG (mirrors C++ assert semantics).
#ifdef NDEBUG
inline constexpr bool ABA_DEBUG = false;
#else
inline constexpr bool ABA_DEBUG = true;
#endif

// ---- SHAKE / RATTLE tuning --------------------------------------------------
inline constexpr double SHAKE_DEGEN_TOL = 1.0e-10; // skip if G_sq < this
inline constexpr double SHAKE_MAX_STEP = 0.5;      // max position correction (Angstrom)
inline constexpr double SHAKE_MAX_MU = 10.0;       // max velocity correction (nm/ps)
inline constexpr int SHAKE_MAX_ITER = 50;
inline constexpr double SHAKE_TOL = 1.0e-4;

// ---- Physical constants -----------------------------------------------------
// Gas constant in kJ / (mol * K). Used for Boltzmann velocity sampling.
// At 300 K: RT = 8.314e-3 * 300 = 2.4942 kJ/mol.
inline constexpr double R_KJ_PER_MOLK = 8.314e-3;

// ---- Memory layout constants ------------------------------------------------
// Transform stride: 4x4 row-major (16 doubles per body).
// Only the top 3 rows [0..2] carry data; row 3 is always [0, 0, 0, 1].
inline constexpr int32_t XFORM_STRIDE = 16;

// 6-vector stride (V_GB, A_GB, c_bias, F_body_spatial, aba_pA, aba_U).
inline constexpr int32_t VEC6_STRIDE = 6;

// 6x6 inertia stride (Mk_G, aba_I_A). Full matrix stored (not symmetric-packed)
// to simplify the ABA hot path.
inline constexpr int32_t MAT6_STRIDE = 36;

// Minimum alignment for all large allocations (bytes).
inline constexpr std::size_t ALLOC_ALIGN = 64; // one cache line

// Damped-least-squares floor for the SHAKE/RATTLE denominator D = G M^-1 G^T.
// Units match D: nm^2 / amu (effective inverse mass along the constraint bond).
// Only bites when D <~ eps, i.e. a near-singular constraint such as a ring
// closure passing through a planar pseudorotation geometry. Raise it to shrink
// the worst-case step (at the cost of a larger residual on singular
// constraints); lower it if well-conditioned constraints converge slowly.
inline constexpr double SHAKE_REG_EPS = 1.0e-6;
