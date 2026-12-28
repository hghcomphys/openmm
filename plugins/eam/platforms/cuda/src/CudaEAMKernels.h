#ifndef CUDA_EAM_KERNELS_H_
#define CUDA_EAM_KERNELS_H_

#include "openmm/EAMKernels.h"
#include "CudaContext.h"
#include "openmm/common/ComputeArray.h"
#include "openmm/common/ComputeKernel.h"

namespace OpenMM {

/**
 * This kernel is invoked by EAMForce to calculate the forces acting on the system and the energy of the system.
 * Pairs are found with tiled all-pairs loops, so the cost grows as the square of the number of particles in the force.
 */
class CudaCalcEAMForceKernel : public CalcEAMForceKernel {
public:
    CudaCalcEAMForceKernel(std::string name, const Platform& platform, CudaContext& cu) : CalcEAMForceKernel(name, platform), cu(cu) {
    }
    void initialize(const System& system, const EAMForce& force);
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy);
    void copyParametersToContext(ContextImpl& context, const EAMForce& force);
private:
    void uploadParameters(const EAMForce& force);
    CudaContext& cu;
    bool periodic;
    double cutoff;
    int numParticles, blockSize;
    ComputeArray params, flags, rho, dFdrho;
    ComputeKernel densityKernel, forceKernel;
};

} // namespace OpenMM

#endif /*CUDA_EAM_KERNELS_H_*/
