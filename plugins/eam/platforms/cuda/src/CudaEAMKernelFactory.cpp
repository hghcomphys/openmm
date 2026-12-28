#include "CudaEAMKernelFactory.h"
#include "CudaEAMKernels.h"
#include "CudaContext.h"
#include "openmm/internal/windowsExport.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/OpenMMException.h"

using namespace OpenMM;

extern "C" OPENMM_EXPORT void registerPlatforms() {
}

// Several EAM plugins export registerKernelFactories(), so the explicit registration function
// below must call a private copy rather than the exported symbol.
static void registerFactories() {
    try {
        Platform& platform = Platform::getPlatformByName("CUDA");
        CudaEAMKernelFactory* factory = new CudaEAMKernelFactory();
        platform.registerKernelFactory(CalcEAMForceKernel::Name(), factory);
    }
    catch (...) {
        // The CUDA platform is not available.
    }
}

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    registerFactories();
}

extern "C" OPENMM_EXPORT void registerEAMCudaKernelFactories() {
    try {
        Platform::getPlatformByName("CUDA");
    }
    catch (...) {
        Platform::registerPlatform(new CudaPlatform());
    }
    registerFactories();
}

KernelImpl* CudaEAMKernelFactory::createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const {
    CudaContext& cu = *static_cast<CudaPlatform::PlatformData*>(context.getPlatformData())->contexts[0];
    if (name == CalcEAMForceKernel::Name())
        return new CudaCalcEAMForceKernel(name, platform, cu);
    throw OpenMMException((std::string("Tried to create kernel with illegal kernel name '")+name+"'").c_str());
}
