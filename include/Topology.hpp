#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

enum NonbondedMethod : std::uint8_t {
    // No cutoff is applied to nonbonded interactions. The full set of N^2 interactions is computed exactly.
    // This necessarily means that periodic boundary conditions cannot be used. This is the default.
    NoCutoff = 0,

    // Interactions beyond the cutoff distance are ignored. Coulomb interactions closer than the cutoff
    // distance are modified using the reaction field method.
    CutoffNonPeriodic,

    // Periodic boundary conditions are used, so that each particle interacts only with the nearest periodic
    // copy of each other particle. Interactions beyond the cutoff distance are ignored. Coulomb interactions
    // closer than the cutoff distance are modified using the reaction field method.
    CutoffPeriodic,

    // Periodic boundary conditions are used, and Ewald summation is used to compute the interaction of each
    // particle with all periodic copies of every other particle.
    Ewald,

    // Periodic boundary conditions are used, and Particle-Mesh Ewald (PME) summation is used to compute the
    // interaction of each particle with all periodic copies of every other particle.
    PME,
};

struct SystemTopology {
    // -------------------------------------------------------------------------
    // Molecule ranges  -- [begin, end) into each array above; length == numMolecules
    // -------------------------------------------------------------------------

    int numMolecules{0};
    std::vector<int> atomsBegin;
    std::vector<int> atomsEnd;
    std::vector<int> bondsBegin;
    std::vector<int> bondsEnd;
    std::vector<int> anglesBegin;
    std::vector<int> anglesEnd;
    std::vector<int> periodicTorsionsBegin;
    std::vector<int> periodicTorsionsEnd;
    std::vector<int> harmonicTorsionsBegin;
    std::vector<int> harmonicTorsionsEnd;
    std::vector<int> zMatrixBegin;
    std::vector<int> zMatrixEnd;
    std::vector<int> ureyBradleyBegin;
    std::vector<int> ureyBradleyEnd;
    std::vector<int> scaling14Begin;
    std::vector<int> scaling14End;
    std::vector<int> exclusionBegin;
    std::vector<int> exclusionEnd;
    std::vector<int> atomsRootIndex;

    // -------------------------------------------------------------------------
    // Atom arrays  (ParmEd order, unit-converted)
    // -------------------------------------------------------------------------

    int numAtoms{0};
    std::vector<double> atomsMass;    ///< Mass.                               [daltons]
    std::vector<double> atomsCharge;  ///< Partial charge.                     [e]
    std::vector<double> atomsSigma;   ///< Lennard-Jones sigma (vdW radius).   [nm]
    std::vector<double> atomsEpsilon; ///< Lennard-Jones epsilon (well depth). [kJ/mol]
    std::vector<double> atomsRadius;  ///< GBSA solvent radius.                [nm]
    std::vector<double> atomsScreen;  ///< OBC screening factor.               [dimensionless]
    std::vector<double> atomsX;       ///< x coordinate (reference structure). [nm]
    std::vector<double> atomsY;       ///< y coordinate (reference structure). [nm]
    std::vector<double> atomsZ;       ///< z coordinate (reference structure). [nm]

    // -------------------------------------------------------------------------
    // Bond arrays  (ParmEd order)
    // -------------------------------------------------------------------------

    int numBonds{0};                      ///< Total bonds (tree + ring-closing).
    std::vector<int> bondsI;              ///< ParmEd index of bond endpoint atom 1.
    std::vector<int> bondsJ;              ///< ParmEd index of bond endpoint atom 2.
    std::vector<double> bondsStiffness;   ///< Harmonic force constant.         [kJ/mol/nm^2]
    std::vector<double> bondsEquilibrium; ///< Equilibrium bond length.         [nm]

    // -------------------------------------------------------------------------
    // Angle arrays
    // -------------------------------------------------------------------------

    int numAngles{0};
    std::vector<int> anglesI;
    std::vector<int> anglesJ;
    std::vector<int> anglesK;
    std::vector<double> anglesEquilibrium; ///< Equilibrium angle.               [rad]
    std::vector<double> anglesStiffness;   ///< Harmonic force constant.         [kJ/mol/rad^2]

    // -------------------------------------------------------------------------
    // Periodic torsion arrays
    // -------------------------------------------------------------------------

    int numPeriodicTorsions{0};
    std::vector<bool> periodicTorsionsImproper;
    std::vector<int> periodicTorsionsI;
    std::vector<int> periodicTorsionsJ;
    std::vector<int> periodicTorsionsK;
    std::vector<int> periodicTorsionsL;
    std::vector<int> periodicTorsionsN;            ///< Periodicity.
    std::vector<double> periodicTorsionsPhase;     ///< Phase offset.             [rad]
    std::vector<double> periodicTorsionsStiffness; ///< Force constant.           [kJ/mol]

    // -------------------------------------------------------------------------
    // Harmonic torsion arrays
    // -------------------------------------------------------------------------

    int numHarmonicTorsions{0};
    std::vector<int> harmonicTorsionsI;
    std::vector<int> harmonicTorsionsJ;
    std::vector<int> harmonicTorsionsK;
    std::vector<int> harmonicTorsionsL;
    std::vector<double> harmonicTorsionsStiffness; ///< Force constant.           [kJ/mol]
    std::vector<double> harmonicTorsionsPhase;     ///< Equilibrium angle.        [rad]

    // -------------------------------------------------------------------------
    // Z-matrix arrays  (tree-traversal order, rooted at atomsRootIndex)
    // Length n; sentinel value -1 fills inapplicable leading rows (see below).
    // -------------------------------------------------------------------------

    int numZMatrixRows{0};
    std::vector<int> zMatrixI; ///< Global atom index of the atom placed at row r.
    std::vector<int> zMatrixJ; ///< Bond-length reference atom.  Row 0   : -1 (root).
    std::vector<int> zMatrixK; ///< Bond-angle reference atom.   Rows 0-1: -1.
    std::vector<int> zMatrixL; ///< Dihedral reference atom.     Rows 0-2: -1.

    // -------------------------------------------------------------------------
    // Urey-Bradley 1-3 interactions
    // -------------------------------------------------------------------------

    int numUreyBradley{0};
    std::vector<int> ureyBradleyI;              ///< Global index of atom 1 (outer atom of angle i-j-k).
    std::vector<int> ureyBradleyK;              ///< Global index of atom 3 (outer atom of angle i-j-k).
    std::vector<double> ureyBradleyStiffness;   ///< Harmonic force constant. [kJ/mol/nm^2]
    std::vector<double> ureyBradleyEquilibrium; ///< Nominal 1-3 distance.                           [nm]

    // -------------------------------------------------------------------------
    // 1-4 pair scaling
    // -------------------------------------------------------------------------

    int numScaling14{0};
    std::vector<int> scaling14I;                ///< Global index of atom 1 (first atom of dihedral i-j-k-l).
    std::vector<int> scaling14L;                ///< Global index of atom 4 (last  atom of dihedral i-j-k-l).
    std::vector<double> scaling14ChargeProduct; ///< q1*q4 pre-scaled by the 1-4 electrostatic factor.  [e^2]
    std::vector<double> scaling14Epsilon;       ///< Combined LJ well depth.                          [kJ/mol]
    std::vector<double> scaling14Sigma;         ///< Combined LJ radius.                              [nm]

    // -------------------------------------------------------------------------
    // Exclusions
    // -------------------------------------------------------------------------

    int numExclusions{0};
    std::vector<int> exclusionI; ///< Global index of atom 1.
    std::vector<int> exclusionJ; ///< Global index of atom 2.

    // -------------------------------------------------------------------------
    // CMAP torsion arrays
    // -------------------------------------------------------------------------

    int cmapGridSize{0};
    std::vector<double> cmapGridEnergy;

    std::vector<int> cmapTorsionMapIndex;
    std::vector<int> cmapTorsionA1;
    std::vector<int> cmapTorsionA2;
    std::vector<int> cmapTorsionA3;
    std::vector<int> cmapTorsionA4;
    std::vector<int> cmapTorsionB1;
    std::vector<int> cmapTorsionB2;
    std::vector<int> cmapTorsionB3;
    std::vector<int> cmapTorsionB4;

    bool hasNBfix = false;
    int numNBTypes = 0;
    std::vector<double> aCoef;
    std::vector<double> bCoef;

    bool useGBSAOBC2 = false;
    double gbsaSolventDielectric = 78.5;
    double gbsaSoluteDielectric = 1.0;

    NonbondedMethod nonbondedMethod = NonbondedMethod::NoCutoff;
    double nonbondedCutoff = 1.2;

    double thermostatTemperature = 300.0;
    double collisionFrequency = 1.0;
    int seed = 0;
};

/// @brief Plain data packet describing a fully initialised RigidBodySystem.
///
/// Produced entirely on the Python side (Union-Find, BFS, axis and x_ref
/// geometry) and passed to Context::initializeRbs() in a single call.
/// C++ unpacks the arrays in order and calls the RBS builder API; no
/// topology analysis is performed on the C++ side.
///
/// All body arrays are in topological order (parents before children).
/// All atom arrays are in body-grouped order (atoms of body 0 first, then
/// body 1, etc., in the same topological order), so each body's atoms form
/// a contiguous slice that can be handed to add_atoms() with a single call.
struct RBSSpec {
    // =========================================================================
    // Counts
    // =========================================================================

    int numBodies{};      ///< Total number of rigid bodies.
    int numAtoms{};       ///< Total number of atoms across all bodies.
    int numConstraints{}; ///< Number of SHAKE distance constraints.
    int numQ{};           ///< Total generalized coordinates (one per PIN joint).

    // =========================================================================
    // Body arrays  (length == numBodies, topological order)
    // =========================================================================

    /// Parent body index for each body; -1 for root bodies (children of Ground).
    std::vector<int> bodyParent;

    /// Joint type for each body as a JointType integer (WELD=0, PIN=1).
    /// Determines how many entries each body contributes to q0 / qIsAngle.
    std::vector<int> bodyJointType;

    /// Joint axis for each body, stored as a flat (numBodies * 3) array in
    /// row-major order.  Expressed in the parent body frame at q=0.
    /// Must be unit length; C++ normalises on use but precision is wasted.
    std::vector<double> bodyAxis;

    /// Reference SE3 transform (parent -> body at q=0) for each body, stored
    /// as a flat (numBodies * 16) row-major array of 4x4 matrices.
    /// Pure translation for world-aligned body frames: [[I | t], [0 | 1]].
    std::vector<double> bodyXRef;

    /// Total mass of each body in daltons (amu), summed over its atoms.
    /// Used by add_body(); the kernel recomputes Mk_G from per-atom masses
    /// during forward_kinematics(), so this value is informational only.
    std::vector<double> bodyMass;

    // =========================================================================
    // Generalized coordinate arrays  (length == numQ)
    // =========================================================================

    /// Initial generalized positions.  All zeros when the input coordinates
    /// are taken as the q=0 reference geometry.
    std::vector<double> q0;

    /// Per-DOF angle flag.  True for every PIN joint DOF; used by the NUTS
    /// sampler to wrap coordinates into (-pi, pi] after each leapfrog step.
    std::vector<bool> qIsAngle;

    // =========================================================================
    // Atom arrays  (length == numAtoms, body-grouped order)
    // =========================================================================

    /// RBS body index (into the topological-order body list) for each atom.
    std::vector<int> atomRigidBodyIndex;

    /// X component of each atom's station (position in body frame, nm).
    std::vector<double> atomStationX;

    /// Y component of each atom's station (position in body frame, nm).
    std::vector<double> atomStationY;

    /// Z component of each atom's station (position in body frame, nm).
    std::vector<double> atomStationZ;

    /// Per-atom mass in daltons (amu).
    std::vector<double> atomMass;

    /// True if the atom is the inboard endpoint of a PIN joint (on the
    /// parent-body side).  Used by force-projection and velocity kernels.
    std::vector<bool> atomIsInboard;

    /// True if the atom is the outboard endpoint of a PIN joint (on the
    /// child-body side).  The outboard atom sits at the child body frame
    /// origin and has station [0, 0, 0] by construction.
    std::vector<bool> atomIsOutboard;

    // =========================================================================
    // SHAKE constraint arrays  (length == numConstraints)
    // =========================================================================

    /// RBS atom index of the first endpoint of each distance constraint.
    std::vector<int> constraintI;

    /// RBS atom index of the second endpoint of each distance constraint.
    std::vector<int> constraintJ;

    /// Target inter-atom distance for each constraint in nm.
    /// Initialised from the input coordinates, so the first SHAKE call
    /// sees zero violation at the reference geometry.
    std::vector<double> constraintDistance;
};