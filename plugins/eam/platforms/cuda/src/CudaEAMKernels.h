#ifndef CUDA_EAM_KERNELS_H_
#define CUDA_EAM_KERNELS_H_

#include "openmm/EAMKernels.h"
#include "CudaContext.h"
#include "openmm/common/ComputeArray.h"
#include "openmm/common/ComputeKernel.h"
#include "openmm/common/ComputeSort.h"

namespace OpenMM {

/**
 * This kernel is invoked by EAMForce to calculate the forces acting on the system and the energy of the system.
 * Neighbors are found with a cell grid that is rebuilt on the device at every evaluation (particles are sorted by cell),
 * so the cost grows linearly with the number of particles in the force.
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
    int numParticles, numActive, blockSize, maxCells;
    ComputeArray params, flags, dFdrho, gridInt, gridReal, sortData, cellStart, cellEnd, sortedPos, sortedIndex;
    ComputeSort sort;
    ComputeKernel gridKernel, assignKernel, rangeKernel, densityKernel, forceKernel;
};

} // namespace OpenMM

#endif /*CUDA_EAM_KERNELS_H_*/
