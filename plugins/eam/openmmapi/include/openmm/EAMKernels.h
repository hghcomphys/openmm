#ifndef EAM_KERNELS_H_
#define EAM_KERNELS_H_

#include "openmm/EAMForce.h"
#include "openmm/KernelImpl.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include <string>

namespace OpenMM {

/**
 * This kernel is invoked by EAMForce to calculate the forces acting on the system and the energy of the system.
 */
class CalcEAMForceKernel : public KernelImpl {
public:
    static std::string Name() {
        return "CalcEAMForce";
    }
    CalcEAMForceKernel(std::string name, const Platform& platform) : KernelImpl(name, platform) {
    }
    /**
     * Initialize the kernel.
     *
     * @param system     the System this kernel will be applied to
     * @param force      the EAMForce this kernel will be used for
     */
    virtual void initialize(const System& system, const EAMForce& force) = 0;
    /**
     * Execute the kernel to calculate the forces and/or energy.
     *
     * @param context        the context in which to execute this kernel
     * @param includeForces  true if forces should be calculated
     * @param includeEnergy  true if the energy should be calculated
     * @return the potential energy due to the force
     */
    virtual double execute(ContextImpl& context, bool includeForces, bool includeEnergy) = 0;
    /**
     * Copy changed parameters over to a context.
     *
     * @param context    the context to copy parameters to
     * @param force      the EAMForce to copy the parameters from
     */
    virtual void copyParametersToContext(ContextImpl& context, const EAMForce& force) = 0;
};

} // namespace OpenMM

#endif /*EAM_KERNELS_H_*/
