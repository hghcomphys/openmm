#include "ReferenceEAMKernelFactory.h"
#include "ReferenceEAMKernels.h"
#include "ReferencePlatform.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/OpenMMException.h"

using namespace OpenMM;

extern "C" OPENMM_EXPORT void registerPlatforms() {
}

// Several EAM plugins export registerKernelFactories(), so the explicit registration function
// below must call a private copy rather than the exported symbol.
static void registerFactories() {
    for (int i = 0; i < Platform::getNumPlatforms(); i++) {
        Platform& platform = Platform::getPlatform(i);
        if (dynamic_cast<ReferencePlatform*>(&platform) != NULL) {
            ReferenceEAMKernelFactory* factory = new ReferenceEAMKernelFactory();
            platform.registerKernelFactory(CalcEAMForceKernel::Name(), factory);
        }
    }
}

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    registerFactories();
}

extern "C" OPENMM_EXPORT void registerEAMReferenceKernelFactories() {
    registerFactories();
}

KernelImpl* ReferenceEAMKernelFactory::createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const {
    if (name == CalcEAMForceKernel::Name())
        return new ReferenceCalcEAMForceKernel(name, platform);
    throw OpenMMException((std::string("Tried to create kernel with illegal kernel name '")+name+"'").c_str());
}
