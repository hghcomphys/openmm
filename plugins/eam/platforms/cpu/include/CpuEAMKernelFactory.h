#ifndef OPENMM_CPUEAMKERNELFACTORY_H_
#define OPENMM_CPUEAMKERNELFACTORY_H_

#include "openmm/KernelFactory.h"

namespace OpenMM {

/**
 * This KernelFactory creates kernels for the CPU implementation of the EAM plugin.
 */

class CpuEAMKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const;
};

} // namespace OpenMM

#endif /*OPENMM_CPUEAMKERNELFACTORY_H_*/
