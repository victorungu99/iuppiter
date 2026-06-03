#include "Context.hpp"

#include "OpenMMContext.hpp"

auto Context::initialize(const SystemTopology& systemTopology) -> bool {
    // this->systemTopology = systemTopology;

    dcdWriter.initialize("trajectory.dcd", systemTopology.numAtoms, false);

    OpenMMContext::get().initialize(systemTopology);

    return true;
}

void Context::initializeRBS(const RBSSpec& spec) {
    rbs_ =
        std::make_unique<rbs::RigidBodySystem>(spec.numBodies, spec.numAtoms, spec.numConstraints, spec.numQ);

    // ---- Bodies (already in topological order) ---------------------------
    int dofCursor = 0;

    for (int b = 0; b < spec.numBodies; ++b) {
        const auto jt = static_cast<JointType>(spec.bodyJointType[b]);
        const int dof = JOINT_DOF[static_cast<int>(jt)];
        const double axis[3] = {
            spec.bodyAxis[3 * b],
            spec.bodyAxis[3 * b + 1],
            spec.bodyAxis[3 * b + 2],
        };

        // vector<bool> has no data(), so copy each DOF flag into a uint8 buffer
        std::vector<uint8_t> isAngleBuf(dof);
        for (int d = 0; d < dof; ++d) {
            isAngleBuf[d] = spec.qIsAngle[dofCursor + d] ? 1u : 0u;
        }

        rbs_->add_body("body_" + std::to_string(b),
                       spec.bodyParent[b],
                       jt,
                       axis,
                       spec.bodyXRef.data() + 16 * b,
                       spec.bodyMass[b],
                       dof > 0 ? spec.q0.data() + dofCursor : nullptr,
                       /*u0=*/nullptr,
                       dof > 0 ? isAngleBuf.data() : nullptr);

        dofCursor += dof;
    }

    // ---- Atoms (body-grouped; scan contiguous slices) --------------------
    {
        // Interleave SoA X/Y/Z into the row-major buffer add_atoms() expects.
        // Reuse a single buffer; resize only when the body is larger than any
        // previously seen body (amortised, no repeated allocation).
        std::vector<double> stationBuf;

        int cursor = 0;
        while (cursor < spec.numAtoms) {
            const int bodyId = spec.atomRigidBodyIndex[cursor];
            int end = cursor;
            while (end < spec.numAtoms && spec.atomRigidBodyIndex[end] == bodyId) {
                ++end;
            }
            const int count = end - cursor;

            stationBuf.resize(count * 3);
            for (int k = 0; k < count; ++k) {
                stationBuf[3 * k] = spec.atomStationX[cursor + k];
                stationBuf[3 * k + 1] = spec.atomStationY[cursor + k];
                stationBuf[3 * k + 2] = spec.atomStationZ[cursor + k];
            }

            const int j0 = rbs_->add_atoms(bodyId, count, stationBuf.data(), spec.atomMass.data() + cursor);

            for (int k = 0; k < count; ++k) {
                rbs_->atom_is_inboard[j0 + k] = spec.atomIsInboard[cursor + k] ? 1u : 0u;
                rbs_->atom_is_outboard[j0 + k] = spec.atomIsOutboard[cursor + k] ? 1u : 0u;
            }

            cursor = end;
        }
    }

    // ---- SHAKE constraints -----------------------------------------------
    for (int k = 0; k < spec.numConstraints; ++k) {
        rbs_->add_constraint(spec.constraintI[k], spec.constraintJ[k], spec.constraintDistance[k]);
    }

    rbs_->finalize();
    rbs_->forward_kinematics();
    rbs_->realize_velocity();


    rbs_->sample_velocities(300.0, 42);
    rbs_->scatter_atom_forces();
    rbs_->project_forces_to_generalized();
    rbs_->realize_articulated_body_inertia();
    rbs_->realize_acceleration();

    for (int i = 0; i < 1000; i++) {
        // std::printf("n_q=%d  n_bodies=%d\n", rbs_->n_q, rbs_->n_bodies);

        // // Print u to confirm sampling actually wrote something
        // for (int d = 0; d < rbs_->n_q; ++d) {
        //     std::printf("  u[%d] = %f\n", d, rbs_->u[d]);
        // }

        // // Print q before and after first step
        // std::printf("q before:\n");
        // for (int d = 0; d < rbs_->n_q; ++d) {
        //     std::printf("  q[%d] = %f\n", d, rbs_->q[d]);
        // }

        rbs_->velocity_verlet_step(1);

        // std::printf("q after:\n");
        // for (int d = 0; d < rbs_->n_q; ++d) {
        //     std::printf("  q[%d] = %f\n", d, rbs_->q[d]);
        // }
        dcdWriter.append(rbs_->pos_world);
    }


    OpenMMContext::get().shutdown();
}