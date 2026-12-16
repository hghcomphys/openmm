#ifndef CPU_EAM_KERNELS_H_
#define CPU_EAM_KERNELS_H_

#include "CpuNeighborList.h"
#include "CpuPlatform.h"
#include "openmm/EAMKernels.h"
#include "openmm/Vec3.h"
#include "openmm/internal/ThreadPool.h"
#include <atomic>
#include <set>
#include <vector>

namespace OpenMM {

/**
 * This kernel is invoked by EAMForce to calculate the forces acting on the system and the energy of the system.
 *
 * The CPU implementation builds its own neighbor list over the particles belonging to the force on every call.
 * The threads then make three passes: electron densities (caching the pairs within the cutoff), embedding
 * energies, and forces.
 */
class CpuCalcEAMForceKernel : public CalcEAMForceKernel {
public:
    CpuCalcEAMForceKernel(const std::string& name, const Platform& platform, CpuPlatform::PlatformData& data) :
            CalcEAMForceKernel(name, platform), data(data), neighborList(4) {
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
    struct Pair {
        int i, j;
        Vec3 delta; // pos[j]-pos[i]
        double r;
    };
    void copyParameters(const EAMForce& force);
    /**
     * This routine contains the code executed by each thread.
     */
    void threadExecute(ThreadPool& threads, int threadIndex);
    CpuPlatform::PlatformData& data;
    CpuNeighborList neighborList;
    std::vector<int> particles;
    std::vector<std::set<int> > noExclusions;
    double A, B, c, c0, c1, c2, c3, c4, d;
    double cutoff;
    bool periodic;
    // The following variables are used to make information accessible to the individual threads.
    std::vector<std::vector<Pair> > threadPairs;
    std::vector<std::vector<double> > threadRho;
    std::vector<double> dFdrho, threadEnergy;
    const Vec3* boxVectors;
    bool includeForces;
    std::atomic<int> atomicCounter;
};

} // namespace OpenMM

#endif /*CPU_EAM_KERNELS_H_*/
