#ifndef REFERENCE_EAM_KERNELS_H_
#define REFERENCE_EAM_KERNELS_H_

#include "ReferencePlatform.h"
#include "openmm/EAMKernels.h"
#include "openmm/Vec3.h"
#include <vector>

namespace OpenMM {

/**
 * This kernel is invoked by EAMForce to calculate the forces acting on the system and the energy of the system.
 *
 * The reference implementation builds a neighbor list on every call and evaluates the potential in double
 * precision with three passes over the list: electron densities, embedding energies, and forces.
 */
class ReferenceCalcEAMForceKernel : public CalcEAMForceKernel {
public:
    ReferenceCalcEAMForceKernel(const std::string& name, const Platform& platform) : CalcEAMForceKernel(name, platform) {
    }
    /**
     * Initialize the kernel.
     *
     * @param system     the System this kernel will be applied to
     * @param force      the EAMForce this kernel will be used for
     */
    void initialize(const System& system, const EAMForce& force);
    /**
     * Execute the kernel to calculate the forces and/or energy.
     *
     * @param context        the context in which to execute this kernel
     * @param includeForces  true if forces should be calculated
     * @param includeEnergy  true if the energy should be calculated
     * @return the potential energy due to the force
     */
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy);
    /**
     * Copy changed parameters over to a context.
     *
     * @param context    the context to copy parameters to
     * @param force      the EAMForce to copy the parameters from
     */
    void copyParametersToContext(ContextImpl& context, const EAMForce& force);
private:
    void copyParameters(const EAMForce& force);
    std::vector<int> particles;
    double A, B, c, c0, c1, c2, c3, c4, d;
    double cutoff;
    bool periodic;
};

} // namespace OpenMM

#endif /*REFERENCE_EAM_KERNELS_H_*/
