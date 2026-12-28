#ifndef OPENMM_CUDAEAMKERNELFACTORY_H_
#define OPENMM_CUDAEAMKERNELFACTORY_H_

#include "openmm/KernelFactory.h"

namespace OpenMM {

/**
 * This KernelFactory creates kernels for the CUDA implementation of the EAM plugin.
 */

class CudaEAMKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const;
};

} // namespace OpenMM

#endif /*OPENMM_CUDAEAMKERNELFACTORY_H_*/
