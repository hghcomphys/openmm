#include "CpuEAMKernelFactory.h"
#include "CpuEAMKernels.h"
#include "CpuPlatform.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/OpenMMException.h"

using namespace OpenMM;

extern "C" OPENMM_EXPORT void registerPlatforms() {
}

// Both the Reference and CPU plugins export registerKernelFactories(), so the explicit registration
// functions below must call a private copy rather than the exported symbol.
static void registerFactories() {
    for (int i = 0; i < Platform::getNumPlatforms(); i++) {
        Platform& platform = Platform::getPlatform(i);
        if (dynamic_cast<CpuPlatform*>(&platform) != NULL) {
            CpuEAMKernelFactory* factory = new CpuEAMKernelFactory();
            platform.registerKernelFactory(CalcEAMForceKernel::Name(), factory);
        }
    }
}

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    registerFactories();
}

extern "C" OPENMM_EXPORT void registerEAMCPUKernelFactories() {
    registerFactories();
}

KernelImpl* CpuEAMKernelFactory::createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const {
    if (name == CalcEAMForceKernel::Name())
        return new CpuCalcEAMForceKernel(name, platform, CpuPlatform::getPlatformData(context));
    throw OpenMMException((std::string("Tried to create kernel with illegal kernel name '")+name+"'").c_str());
}
