#ifndef OPENMM_REFERENCEEAMKERNELFACTORY_H_
#define OPENMM_REFERENCEEAMKERNELFACTORY_H_

#include "openmm/KernelFactory.h"

namespace OpenMM {

/**
 * This KernelFactory creates kernels for the reference implementation of the EAM plugin.
 */

class ReferenceEAMKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const;
};

} // namespace OpenMM

#endif /*OPENMM_REFERENCEEAMKERNELFACTORY_H_*/
