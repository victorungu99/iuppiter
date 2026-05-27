#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "Context.hpp"

namespace py = pybind11;

PYBIND11_MODULE(MODULE_NAME, module) {
    py::enum_<NonbondedMethod>(module, "NonbondedMethod", R"doc(
Methods for computing nonbonded interactions.
)doc")
        .value("NO_CUTOFF", NonbondedMethod::NoCutoff, R"doc(
No cutoff is applied to nonbonded interactions.

The full set of N^2 interactions is computed exactly.
Periodic boundary conditions cannot be used.
This is the default.
)doc")
        .value("CUTOFF_NON_PERIODIC", NonbondedMethod::CutoffNonPeriodic, R"doc(
Interactions beyond the cutoff distance are ignored.

Coulomb interactions closer than the cutoff distance
are modified using the reaction field method.
)doc")
        .value("CUTOFF_PERIODIC", NonbondedMethod::CutoffPeriodic, R"doc(
Periodic boundary conditions are used.

Each particle interacts only with the nearest periodic
copy of each other particle.

Interactions beyond the cutoff distance are ignored.

Coulomb interactions closer than the cutoff distance
are modified using the reaction field method.
)doc")
        .value("EWALD", NonbondedMethod::Ewald, R"doc(
Periodic boundary conditions are used.

Ewald summation is used to compute the interaction
of each particle with all periodic copies of every
other particle.
)doc")
        .value("PME", NonbondedMethod::PME, R"doc(
Periodic boundary conditions are used.

Particle-Mesh Ewald (PME) summation is used to compute
the interaction of each particle with all periodic
copies of every other particle.
)doc")
        .export_values();

    py::class_<SystemTopology>(module, "SystemTopology")
        .def(py::init<>())
        .def_readwrite("num_molecules", &SystemTopology::numMolecules, "Total number of molecules.")
        .def_readwrite("atoms_root_index",
                       &SystemTopology::atomsRootIndex,
                       "Per-molecule index of the root atom for Z-matrix tree traversal.")

        // Atoms
        .def_readwrite("num_atoms", &SystemTopology::numAtoms, "Total number of atoms.")
        .def_readwrite("atoms_mass", &SystemTopology::atomsMass, "Mass in daltons [Da].")
        .def_readwrite("atoms_charge",
                       &SystemTopology::atomsCharge,
                       "Partial charge in units of the proton charge [e].")
        .def_readwrite("atoms_sigma",
                       &SystemTopology::atomsSigma,
                       "Lennard-Jones sigma (van der Waals radius) in nanometers [nm].")
        .def_readwrite("atoms_epsilon",
                       &SystemTopology::atomsEpsilon,
                       "Lennard-Jones epsilon (well depth) in kilojoules per mole [kJ/mol].")
        .def_readwrite("atoms_radius",
                       &SystemTopology::atomsRadius,
                       "GBSA implicit-solvent radius in nanometers [nm].")
        .def_readwrite("atoms_screen", &SystemTopology::atomsScreen, "OBC screening factor (dimensionless).")
        .def_readwrite("atoms_x",
                       &SystemTopology::atomsX,
                       "x coordinate of the reference structure in nanometers [nm].")
        .def_readwrite("atoms_y",
                       &SystemTopology::atomsY,
                       "y coordinate of the reference structure in nanometers [nm].")
        .def_readwrite("atoms_z",
                       &SystemTopology::atomsZ,
                       "z coordinate of the reference structure in nanometers [nm].")

        // Bonds
        .def_readwrite("num_bonds",
                       &SystemTopology::numBonds,
                       "Total number of bonds (tree bonds plus ring-closing bonds).")
        .def_readwrite("bonds_i", &SystemTopology::bondsI, "ParmEd atom index of bond endpoint atom 1.")
        .def_readwrite("bonds_j", &SystemTopology::bondsJ, "ParmEd atom index of bond endpoint atom 2.")
        .def_readwrite(
            "bonds_stiffness",
            &SystemTopology::bondsStiffness,
            "Harmonic bond force constant in kilojoules per mole per nanometer squared [kJ/mol/nm^2].")
        .def_readwrite("bonds_equilibrium",
                       &SystemTopology::bondsEquilibrium,
                       "Equilibrium bond length in nanometers [nm].")

        // Angles
        .def_readwrite("num_angles", &SystemTopology::numAngles, "Total number of angles.")
        .def_readwrite("angles_i", &SystemTopology::anglesI, "Global index of angle atom 1 (outer).")
        .def_readwrite("angles_j", &SystemTopology::anglesJ, "Global index of angle atom 2 (central).")
        .def_readwrite("angles_k", &SystemTopology::anglesK, "Global index of angle atom 3 (outer).")
        .def_readwrite("angles_equilibrium",
                       &SystemTopology::anglesEquilibrium,
                       "Equilibrium bond angle in radians [rad].")
        .def_readwrite(
            "angles_stiffness",
            &SystemTopology::anglesStiffness,
            "Harmonic angle force constant in kilojoules per mole per radian squared [kJ/mol/rad^2].")

        // Periodic torsions
        .def_readwrite("num_periodic_torsions",
                       &SystemTopology::numPeriodicTorsions,
                       "Total number of periodic torsion terms.")
        .def_readwrite("periodic_torsions_improper",
                       &SystemTopology::periodicTorsionsImproper,
                       "True if the torsion is an improper (out-of-plane) term.")
        .def_readwrite("periodic_torsions_i",
                       &SystemTopology::periodicTorsionsI,
                       "Global index of torsion atom 1.")
        .def_readwrite("periodic_torsions_j",
                       &SystemTopology::periodicTorsionsJ,
                       "Global index of torsion atom 2.")
        .def_readwrite("periodic_torsions_k",
                       &SystemTopology::periodicTorsionsK,
                       "Global index of torsion atom 3.")
        .def_readwrite("periodic_torsions_l",
                       &SystemTopology::periodicTorsionsL,
                       "Global index of torsion atom 4.")
        .def_readwrite("periodic_torsions_n",
                       &SystemTopology::periodicTorsionsN,
                       "Torsion periodicity (integer, dimensionless).")
        .def_readwrite("periodic_torsions_phase",
                       &SystemTopology::periodicTorsionsPhase,
                       "Phase offset in radians [rad].")
        .def_readwrite("periodic_torsions_stiffness",
                       &SystemTopology::periodicTorsionsStiffness,
                       "Force constant in kilojoules per mole [kJ/mol].")

        // Harmonic torsions
        .def_readwrite("num_harmonic_torsions",
                       &SystemTopology::numHarmonicTorsions,
                       "Total number of harmonic torsion terms.")
        .def_readwrite("harmonic_torsions_i",
                       &SystemTopology::harmonicTorsionsI,
                       "Global index of torsion atom 1.")
        .def_readwrite("harmonic_torsions_j",
                       &SystemTopology::harmonicTorsionsJ,
                       "Global index of torsion atom 2.")
        .def_readwrite("harmonic_torsions_k",
                       &SystemTopology::harmonicTorsionsK,
                       "Global index of torsion atom 3.")
        .def_readwrite("harmonic_torsions_l",
                       &SystemTopology::harmonicTorsionsL,
                       "Global index of torsion atom 4.")
        .def_readwrite("harmonic_torsions_stiffness",
                       &SystemTopology::harmonicTorsionsStiffness,
                       "Force constant in kilojoules per mole [kJ/mol].")
        .def_readwrite("harmonic_torsions_phase",
                       &SystemTopology::harmonicTorsionsPhase,
                       "Equilibrium dihedral angle in radians [rad].")

        // Z-matrix
        .def_readwrite("num_z_matrix_rows",
                       &SystemTopology::numZMatrixRows,
                       "Number of Z-matrix rows (equals number of atoms).")
        .def_readwrite("z_matrix_i",
                       &SystemTopology::zMatrixI,
                       "Global atom index of the atom placed at row r.")
        .def_readwrite(
            "z_matrix_j",
            &SystemTopology::zMatrixJ,
            "Bond-length reference atom at row r. Row 0 holds sentinel -1 (root has no bond reference).")
        .def_readwrite("z_matrix_k",
                       &SystemTopology::zMatrixK,
                       "Bond-angle reference atom at row r. Rows 0-1 hold sentinel -1.")
        .def_readwrite("z_matrix_l",
                       &SystemTopology::zMatrixL,
                       "Dihedral reference atom at row r. Rows 0-2 hold sentinel -1.")

        // Urey-Bradley
        .def_readwrite("num_urey_bradley",
                       &SystemTopology::numUreyBradley,
                       "Total number of Urey-Bradley 1-3 terms.")
        .def_readwrite("urey_bradley_i",
                       &SystemTopology::ureyBradleyI,
                       "Global index of atom 1 (outer atom of angle i-j-k).")
        .def_readwrite("urey_bradley_k",
                       &SystemTopology::ureyBradleyK,
                       "Global index of atom 3 (outer atom of angle i-j-k).")
        .def_readwrite("urey_bradley_stiffness",
                       &SystemTopology::ureyBradleyStiffness,
                       "Harmonic force constant in kilojoules per mole per nanometer squared [kJ/mol/nm^2].")
        .def_readwrite("urey_bradley_equilibrium",
                       &SystemTopology::ureyBradleyEquilibrium,
                       "Nominal 1-3 distance in nanometers [nm].")

        // 1-4 scaling
        .def_readwrite("num_scaling14",
                       &SystemTopology::numScaling14,
                       "Total number of 1-4 pair scaling terms.")
        .def_readwrite("scaling14_i",
                       &SystemTopology::scaling14I,
                       "Global index of atom 1 (first atom of dihedral i-j-k-l).")
        .def_readwrite("scaling14_l",
                       &SystemTopology::scaling14L,
                       "Global index of atom 4 (last atom of dihedral i-j-k-l).")
        .def_readwrite("scaling14_charge_product",
                       &SystemTopology::scaling14ChargeProduct,
                       "q1 times q4 pre-scaled by the 1-4 electrostatic factor, in units of proton charge "
                       "squared [e^2].")
        .def_readwrite("scaling14_epsilon",
                       &SystemTopology::scaling14Epsilon,
                       "Combined Lennard-Jones well depth in kilojoules per mole [kJ/mol].")
        .def_readwrite("scaling14_sigma",
                       &SystemTopology::scaling14Sigma,
                       "Combined Lennard-Jones radius in nanometers [nm].")

        // Exclusions
        .def_readwrite("num_exclusions",
                       &SystemTopology::numExclusions,
                       "Total number of non-bonded exclusion pairs.")
        .def_readwrite("exclusion_i",
                       &SystemTopology::exclusionI,
                       "Global index of atom 1 of the excluded pair.")
        .def_readwrite("exclusion_j",
                       &SystemTopology::exclusionJ,
                       "Global index of atom 2 of the excluded pair.")

        // CMAP
        .def_readwrite("cmap_grid_size",
                       &SystemTopology::cmapGridSize,
                       "Dimension of each CMAP grid (grid has cmap_grid_size x cmap_grid_size points).")
        .def_readwrite("cmap_grid_energy",
                       &SystemTopology::cmapGridEnergy,
                       "Flattened CMAP energy grid in row-major order in kilojoules per mole [kJ/mol].")
        .def_readwrite("cmap_torsion_map_index",
                       &SystemTopology::cmapTorsionMapIndex,
                       "Index into the CMAP grid table for each torsion pair.")
        .def_readwrite("cmap_torsion_a1", &SystemTopology::cmapTorsionA1, "Global index of torsion A atom 1.")
        .def_readwrite("cmap_torsion_a2", &SystemTopology::cmapTorsionA2, "Global index of torsion A atom 2.")
        .def_readwrite("cmap_torsion_a3", &SystemTopology::cmapTorsionA3, "Global index of torsion A atom 3.")
        .def_readwrite("cmap_torsion_a4", &SystemTopology::cmapTorsionA4, "Global index of torsion A atom 4.")
        .def_readwrite("cmap_torsion_b1", &SystemTopology::cmapTorsionB1, "Global index of torsion B atom 1.")
        .def_readwrite("cmap_torsion_b2", &SystemTopology::cmapTorsionB2, "Global index of torsion B atom 2.")
        .def_readwrite("cmap_torsion_b3", &SystemTopology::cmapTorsionB3, "Global index of torsion B atom 3.")
        .def_readwrite("cmap_torsion_b4", &SystemTopology::cmapTorsionB4, "Global index of torsion B atom 4.")

        // Molecule ranges
        .def_readwrite("atoms_begin",
                       &SystemTopology::atomsBegin,
                       "Begin index into atoms arrays for each molecule. Length equals num_molecules.")
        .def_readwrite("atoms_end",
                       &SystemTopology::atomsEnd,
                       "End index (exclusive) into atoms arrays for each molecule.")
        .def_readwrite("bonds_begin",
                       &SystemTopology::bondsBegin,
                       "Begin index into bonds arrays for each molecule.")
        .def_readwrite("bonds_end",
                       &SystemTopology::bondsEnd,
                       "End index (exclusive) into bonds arrays for each molecule.")
        .def_readwrite("angles_begin",
                       &SystemTopology::anglesBegin,
                       "Begin index into angles arrays for each molecule.")
        .def_readwrite("angles_end",
                       &SystemTopology::anglesEnd,
                       "End index (exclusive) into angles arrays for each molecule.")
        .def_readwrite("periodic_torsions_begin",
                       &SystemTopology::periodicTorsionsBegin,
                       "Begin index into periodic torsions arrays for each molecule.")
        .def_readwrite("periodic_torsions_end",
                       &SystemTopology::periodicTorsionsEnd,
                       "End index (exclusive) into periodic torsions arrays for each molecule.")
        .def_readwrite("harmonic_torsions_begin",
                       &SystemTopology::harmonicTorsionsBegin,
                       "Begin index into harmonic torsions arrays for each molecule.")
        .def_readwrite("harmonic_torsions_end",
                       &SystemTopology::harmonicTorsionsEnd,
                       "End index (exclusive) into harmonic torsions arrays for each molecule.")
        .def_readwrite("z_matrix_begin",
                       &SystemTopology::zMatrixBegin,
                       "Begin index into Z-matrix arrays for each molecule.")
        .def_readwrite("z_matrix_end",
                       &SystemTopology::zMatrixEnd,
                       "End index (exclusive) into Z-matrix arrays for each molecule.")
        .def_readwrite("urey_bradley_begin",
                       &SystemTopology::ureyBradleyBegin,
                       "Begin index into Urey-Bradley arrays for each molecule.")
        .def_readwrite("urey_bradley_end",
                       &SystemTopology::ureyBradleyEnd,
                       "End index (exclusive) into Urey-Bradley arrays for each molecule.")
        .def_readwrite("scaling14_begin",
                       &SystemTopology::scaling14Begin,
                       "Begin index into 1-4 scaling arrays for each molecule.")
        .def_readwrite("scaling14_end",
                       &SystemTopology::scaling14End,
                       "End index (exclusive) into 1-4 scaling arrays for each molecule.")
        .def_readwrite("exclusion_begin",
                       &SystemTopology::exclusionBegin,
                       "Begin index into exclusions arrays for each molecule.")
        .def_readwrite("exclusion_end",
                       &SystemTopology::exclusionEnd,
                       "End index (exclusive) into exclusions arrays for each molecule.")

        // NBfix pairwise corrections
        .def_readwrite("has_nbfix",
                       &SystemTopology::hasNBfix,
                       "True if NBfix pairwise corrections are present.")
        .def_readwrite("num_nb_types",
                       &SystemTopology::numNBTypes,
                       "Number of distinct nonbonded atom types.")
        .def_readwrite("a_coef",
                       &SystemTopology::aCoef,
                       "Lennard-Jones A coefficients (repulsive term) for each type pair, stored as a flat "
                       "upper-triangular matrix in kJ/mol*nm^12.")
        .def_readwrite("b_coef",
                       &SystemTopology::bCoef,
                       "Lennard-Jones B coefficients (attractive term) for each type pair, stored as a flat "
                       "upper-triangular matrix in kJ/mol*nm^6.")

        // GBSA implicit solvent
        .def_readwrite("use_gbsa_obc2",
                       &SystemTopology::useGBSAOBC2,
                       "True if the GBSA OBC2 implicit solvent model is active.")
        .def_readwrite(
            "gbsa_solvent_dielectric",
            &SystemTopology::gbsaSolventDielectric,
            "Relative dielectric constant of the solvent (dimensionless). Default 78.5 (water at 298 K).")
        .def_readwrite("gbsa_solute_dielectric",
                       &SystemTopology::gbsaSoluteDielectric,
                       "Relative dielectric constant of the solute interior (dimensionless). Default 1.0.")

        // Nonbonded settings
        .def_readwrite("nonbonded_method",
                       &SystemTopology::nonbondedMethod,
                       "Algorithm used to evaluate nonbonded interactions.")
        .def_readwrite("nonbonded_cutoff",
                       &SystemTopology::nonbondedCutoff,
                       "Distance cutoff for nonbonded interactions in nanometers [nm].")

        // Thermostat
        .def_readwrite("thermostat_temperature",
                       &SystemTopology::thermostatTemperature,
                       "Target temperature for the Langevin thermostat in Kelvin [K].")
        .def_readwrite("collision_frequency",
                       &SystemTopology::collisionFrequency,
                       "Langevin collision frequency (friction coefficient) in inverse picoseconds [ps^-1].")
        .def_readwrite("seed",
                       &SystemTopology::seed,
                       "Random number seed for the integrator. 0 means system-generated.");

    py::class_<RBSSpec>(module, "RBSSpec")
        .def(py::init<>())
        .def_readwrite("num_bodies", &RBSSpec::numBodies, "Total number of rigid bodies.")
        .def_readwrite("num_atoms", &RBSSpec::numAtoms, "Total number of atoms across all bodies.")
        .def_readwrite("num_constraints", &RBSSpec::numConstraints, "Number of SHAKE distance constraints.")
        .def_readwrite("num_q", &RBSSpec::numQ, "Total generalized coordinates (one per PIN joint).")
        .def_readwrite("body_parent",
                       &RBSSpec::bodyParent,
                       "Parent body index per body (-1 for roots). Topological order.")
        .def_readwrite("body_joint_type",
                       &RBSSpec::bodyJointType,
                       "Joint type per body as int (WELD=0, PIN=1). Topological order.")
        .def_readwrite("body_axis",
                       &RBSSpec::bodyAxis,
                       "Joint axes, flat (num_bodies * 3) row-major. Unit length, parent frame.")
        .def_readwrite("body_x_ref",
                       &RBSSpec::bodyXRef,
                       "Reference SE3 transforms, flat (num_bodies * 16) row-major. Parent->body at q=0.")
        .def_readwrite("body_mass",
                       &RBSSpec::bodyMass,
                       "Total body mass in daltons (amu). One entry per body.")
        .def_readwrite("q0",
                       &RBSSpec::q0,
                       "Initial generalized positions (num_q,). All zeros for q=0 reference geometry.")
        .def_readwrite("q_is_angle",
                       &RBSSpec::qIsAngle,
                       "Per-DOF angle flag (num_q,). True for every PIN joint DOF.")
        .def_readwrite("atom_rigid_body_index",
                       &RBSSpec::atomRigidBodyIndex,
                       "RBS body index per atom (num_atoms,). Body-grouped order.")
        .def_readwrite("atom_station_x",
                       &RBSSpec::atomStationX,
                       "Atom station X in body frame, nm (num_atoms,).")
        .def_readwrite("atom_station_y",
                       &RBSSpec::atomStationY,
                       "Atom station Y in body frame, nm (num_atoms,).")
        .def_readwrite("atom_station_z",
                       &RBSSpec::atomStationZ,
                       "Atom station Z in body frame, nm (num_atoms,).")
        .def_readwrite("atom_mass", &RBSSpec::atomMass, "Per-atom mass in daltons (num_atoms,).")
        .def_readwrite("atom_is_inboard",
                       &RBSSpec::atomIsInboard,
                       "True if atom is the inboard endpoint of a PIN joint (num_atoms,).")
        .def_readwrite("atom_is_outboard",
                       &RBSSpec::atomIsOutboard,
                       "True if atom is the outboard endpoint of a PIN joint (num_atoms,).")
        .def_readwrite("constraint_i",
                       &RBSSpec::constraintI,
                       "RBS atom index of first SHAKE endpoint (num_constraints,).")
        .def_readwrite("constraint_j",
                       &RBSSpec::constraintJ,
                       "RBS atom index of second SHAKE endpoint (num_constraints,).")
        .def_readwrite("constraint_distance",
                       &RBSSpec::constraintDistance,
                       "Target inter-atom distance in nm (num_constraints,).");

    py::class_<Context>(module, "Context")
        .def(py::init<>())
        .def("initialize", &Context::initialize, py::arg("system_topology"))
        .def("initialize_rbs",
             &Context::initializeRBS,
             py::arg("spec"),
             "Construct the RigidBodySystem from a precomputed RBSSpec. "
             "C++ owns the system entirely after this call.");
}