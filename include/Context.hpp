#pragma once

#include <memory>

#include "DCDWriter.hpp"
#include "OpenMMContext.hpp"
#include "RBS.hpp"
#include "Topology.hpp"

class Context {
    public:
    auto initialize(const SystemTopology& systemTopology) -> bool;

    /// @brief Construct and own a RigidBodySystem from a precomputed RBSSpec.
    ///
    /// All topology analysis (Union-Find, BFS, axis and x_ref geometry) is
    /// performed on the Python side.  This method only calls the RBS builder
    /// API in order and runs the initial kinematics pass.  Calling again
    /// replaces the existing system.
    ///
    /// @param spec Fully populated spec produced by Context.build_rbs_spec().
    void initializeRBS(const RBSSpec& spec);

    private:
    // SystemTopology systemTopology;
    // OpenMMContext openMM;
    dcd::Writer dcdWriter;
    std::unique_ptr<rbs::RigidBodySystem> rbs_;
};