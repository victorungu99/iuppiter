#pragma once

#include <cstddef>
#include <vector>

#include "OpenMM.h"
#include "Topology.hpp"

class OpenMMContext {
    //     public:
    //     static auto initialize(const std::vector<std::vector<int>>& worlds,
    //                            const SystemTopology& systemTopology,
    //                            const ForceFieldParams& ffParams,
    //                            const SimulationSettings& simSettings) -> bool;

    //     static auto get() -> OpenMMContext& {
    //         static OpenMMContext omm;
    //         return omm;
    //     }

    //     static void shutdown() {
    //         OpenMMContext& omm = get();

    //         omm.integrator.reset();
    //         omm.context.reset();
    //         omm.system.reset();
    //         omm.initialized = false;
    //     }

    //     void setActiveForceGroup(int forceGroupIndex);

    //     void setVelocitiesToTemperature(double temperature, int seed) {
    //         ensureInitialized();
    //         context->setVelocitiesToTemperature(temperature, seed);
    //     }

    //     [[nodiscard]] auto getPotentialEnergy() const -> double {
    //         ensureInitialized();
    //         return potentialEnergy;
    //     }

    //     [[nodiscard]] auto getKineticEnergy() const -> double {
    //         ensureInitialized();
    //         return kineticEnergy;
    //     }

    //     // [[nodiscard]] auto getPositions() const -> const std::vector<SimTK::Vec3>& {
    //     //     ensureInitialized();
    //     //     return simbodyAtomsPositionsCache;
    //     // }

    //     // [[nodiscard]] auto getVelocities() const -> const std::vector<SimTK::Vec3>& {
    //     //     ensureInitialized();
    //     //     return simbodyAtomsVelocitiesCache;
    //     // }

    //     // [[nodiscard]] auto getPositionsCache() const -> const std::vector<OpenMM::Vec3>& {
    //     //     ensureInitialized();
    //     //     return ommAtomsPositionsCache;
    //     // }

    //     // [[nodiscard]] auto getVelocitiesCache() const -> const std::vector<OpenMM::Vec3>& {
    //     //     ensureInitialized();
    //     //     return ommAtomsVelocitiesCache;
    //     // }

    //     void updatePositionsCache(const NonBondedMappings& nonBondedMappings,
    //                               const std::vector<SimTK::Vec3>& inclAtomPos_G);

    //     void evaluateEnergiesFromPositionCache(double& newPotentialEnergy, double& newKineticEnergy);

    //     void evaluateForcesFromPositionsCache(const NonBondedMappings& nonBondedMappings,
    //                                           const SimTK::Vector_<SimTK::Vec3>& inclAtomStation_G,
    //                                           SimTK::Vector_<SimTK::SpatialVec>& inclBodyForces_G) const;

    //     [[nodiscard]] auto evaluatePotentialEnergyFromPositionsCache() const -> double;

    //     auto integrateTrajectory(int steps, double timeStepInPicoseconds) -> bool;
    //     auto integrateTrajectory(std::vector<OpenMM::Vec3>& positions,
    //                              int direction,
    //                              std::vector<OpenMM::Vec3>& velocities,
    //                              int steps,
    //                              double timeStepInPicoseconds,
    //                              double& potentialEnergy,
    //                              double& kineticEnergy) -> bool;

    //     auto computePeriodicBoxVectors_Context(double a_length,
    //                                            double b_length,
    //                                            double c_length,
    //                                            double alpha,
    //                                            double beta,
    //                                            double gamma)
    //         -> std::tuple<OpenMM::Vec3, OpenMM::Vec3, OpenMM::Vec3>;

    //     private:
    //     OpenMMContext() = default;

    //     void ensureInitialized() const {
    //         if (!initialized) {
    //             throw std::runtime_error("OPENMM subsystem not initialized. Call OPENMM::initialize()
    //             before "
    //                                      "using any other functions.");
    //         }
    //     }

    //     auto isSameRigidBody(int wIx, int src, int dst) -> bool {
    //         const bool sameMbx = atomMbxByWorld[wIx][src] == atomMbxByWorld[wIx][dst];
    //         const bool validRigidBodySize = numAtomsInRigidBodiesByWorld[wIx][atomMbxByWorld[wIx][src]] >
    //         1; return sameMbx && validRigidBodySize;
    //     }

    //     [[nodiscard]] auto computeIntraRigidPairs(int wIx, int minBondedDistance)
    //         -> std::vector<std::pair<int, int>>;

    //     [[nodiscard]] auto createNonbondedForce(const std::vector<RoboAtom>& atoms,
    //                                             const std::vector<Scaling14>& scaling14s,
    //                                             const std::vector<Exclusion>& exclusions,
    //                                             const ForceFieldParams& ffParams,
    //                                             bool hasNBfix) -> OpenMM::NonbondedForce*;
    //     [[nodiscard]] auto createGBSAOBCForce(const std::vector<RoboAtom>& atoms,
    //                                           const ForceFieldParams& ffParams) -> OpenMM::GBSAOBCForce*;
    //     [[nodiscard]] auto createCustomNonbondedForce(const std::vector<RoboAtom>& atoms,
    //                                                   const std::vector<Scaling14>& scaling14s,
    //                                                   const std::vector<Exclusion>& exclusions,
    //                                                   const ForceFieldParams& ffParams,
    //                                                   bool useSwitchingFunction,
    //                                                   double switchingDistance) ->
    //                                                   OpenMM::CustomNonbondedForce*;
    //     [[nodiscard]] auto createHarmonicBondForce() -> OpenMM::HarmonicBondForce*;
    //     [[nodiscard]] auto createHarmonicAngleForce() -> OpenMM::HarmonicAngleForce*;
    //     [[nodiscard]] auto createPeriodicTorsionForce() -> OpenMM::PeriodicTorsionForce*;
    //     [[nodiscard]] auto createImproperHarmonicTorsionForce() -> OpenMM::CustomTorsionForce*;
    //     [[nodiscard]] auto createCMAPTorsionForce() -> OpenMM::CMAPTorsionForce*;
    //     [[nodiscard]] auto createUreyBradleyForce() -> OpenMM::HarmonicBondForce*;

    //     std::vector<std::vector<int>> atomMbxByWorld;
    //     SystemTopology systemTopology;
    //     ForceFieldParams ffParams;
    //     SimulationSettings simSettings;

    //     std::vector<std::unordered_map<int, int>> numAtomsInRigidBodiesByWorld;
    //     int numWorlds = 0;

    //     std::unique_ptr<OpenMM::Context> context;
    //     std::unique_ptr<OpenMM::System> system;
    //     std::unique_ptr<OpenMM::Integrator> integrator;

    //     std::size_t numAtoms = 0;
    //     std::vector<OpenMM::Vec3> ommAtomsPositionsCache;
    //     // std::vector<OpenMM::Vec3> ommAtomsPositionsCacheOld;
    //     // std::vector<OpenMM::Vec3> ommAtomsVelocitiesCache;
    //     // std::vector<SimTK::Vec3> simbodyAtomsPositionsCache;
    //     // std::vector<SimTK::Vec3> simbodyAtomsVelocitiesCache;
    //     double potentialEnergy = 0, kineticEnergy = 0;

    //     bool enforcePeriodicBox = false;
    //     bool initialized = false;
};
