#include "CudaEAMKernels.h"
#include "CudaEAMKernelSources.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/common/ContextSelector.h"
#include <algorithm>
#include <map>
#include <string>
#include <vector>

using namespace OpenMM;
using namespace std;

void CudaCalcEAMForceKernel::uploadParameters(const EAMForce& force) {
    double A, B, c, c0, c1, c2, c3, c4, d;
    force.getParameters(A, B, c, c0, c1, c2, c3, c4, d);
    cutoff = force.getCutoffDistance();
    vector<double> values = {A*A, B*B, c, c0, c1, c2, c3, c4, d, cutoff};
    if (cu.getUseDoublePrecision())
        params.upload(values);
    else {
        vector<float> floatValues(values.begin(), values.end());
        params.upload(floatValues);
    }
    vector<int> flagValues(cu.getPaddedNumAtoms(), 0);
    for (int i = 0; i < force.getNumParticles(); i++) {
        int particle;
        force.getParticleParameters(i, particle);
        flagValues[particle] = 1;
    }
    flags.upload(flagValues);
}

void CudaCalcEAMForceKernel::initialize(const System& system, const EAMForce& force) {
    ContextSelector selector(cu);
    numParticles = force.getNumParticles();
    periodic = force.usesPeriodicBoundaryConditions();
    int elementSize = (cu.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
    int paddedAtoms = cu.getPaddedNumAtoms();
    params.initialize(cu, 10, elementSize, "eamParams");
    flags.initialize<int>(cu, paddedAtoms, "eamFlags");
    rho.initialize(cu, paddedAtoms, elementSize, "eamRho");
    dFdrho.initialize(cu, paddedAtoms, elementSize, "eamDFdRho");
    uploadParameters(force);

    blockSize = 128;
    map<string, string> defines;
    defines["THREAD_BLOCK_SIZE"] = cu.intToString(blockSize);
    if (periodic)
        defines["USE_PERIODIC"] = "1";
    ComputeProgram program = cu.compileProgram(CudaEAMKernelSources::eam, defines);
    densityKernel = program->createKernel("computeEAMDensity");
    forceKernel = program->createKernel("computeEAMForces");
    densityKernel->addArg(cu.getNumAtoms());
    densityKernel->addArg(cu.getPosq());
    densityKernel->addArg(cu.getAtomIndexArray());
    densityKernel->addArg(flags);
    densityKernel->addArg(params);
    densityKernel->addArg(rho);
    densityKernel->addArg(dFdrho);
    densityKernel->addArg();
    for (int i = 0; i < 5; i++)
        densityKernel->addArg();
    forceKernel->addArg(cu.getNumAtoms());
    forceKernel->addArg(cu.getPaddedNumAtoms());
    forceKernel->addArg(cu.getPosq());
    forceKernel->addArg(cu.getAtomIndexArray());
    forceKernel->addArg(flags);
    forceKernel->addArg(params);
    forceKernel->addArg(dFdrho);
    forceKernel->addArg();
    forceKernel->addArg();
    for (int i = 0; i < 5; i++)
        forceKernel->addArg();
}

static void setBoxArgs(ComputeContext& cc, ComputeKernel kernel, int index) {
    Vec3 a, b, c;
    cc.getPeriodicBoxVectors(a, b, c);
    if (cc.getUseDoublePrecision()) {
        kernel->setArg(index++, mm_double4(a[0], b[1], c[2], 0.0));
        kernel->setArg(index++, mm_double4(1.0/a[0], 1.0/b[1], 1.0/c[2], 0.0));
        kernel->setArg(index++, mm_double4(a[0], a[1], a[2], 0.0));
        kernel->setArg(index++, mm_double4(b[0], b[1], b[2], 0.0));
        kernel->setArg(index, mm_double4(c[0], c[1], c[2], 0.0));
    }
    else {
        kernel->setArg(index++, mm_float4((float) a[0], (float) b[1], (float) c[2], 0.0f));
        kernel->setArg(index++, mm_float4(1.0f/(float) a[0], 1.0f/(float) b[1], 1.0f/(float) c[2], 0.0f));
        kernel->setArg(index++, mm_float4((float) a[0], (float) a[1], (float) a[2], 0.0f));
        kernel->setArg(index++, mm_float4((float) b[0], (float) b[1], (float) b[2], 0.0f));
        kernel->setArg(index, mm_float4((float) c[0], (float) c[1], (float) c[2], 0.0f));
    }
}

double CudaCalcEAMForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    ContextSelector selector(cu);
    if (numParticles == 0 || cu.getContextIndex() != 0)
        return 0.0;
    if (periodic) {
        Vec3 a, b, c;
        cu.getPeriodicBoxVectors(a, b, c);
        if (a[0] < 2*cutoff || b[1] < 2*cutoff || c[2] < 2*cutoff)
            throw OpenMMException("EAMForce: The periodic box size has decreased to less than twice the cutoff distance");
    }
    densityKernel->setArg(7, cu.getEnergyBuffer());
    forceKernel->setArg(7, cu.getLongForceBuffer());
    forceKernel->setArg(8, cu.getEnergyBuffer());
    setBoxArgs(cu, densityKernel, 8);
    setBoxArgs(cu, forceKernel, 9);
    int threads = ((cu.getNumAtoms()+blockSize-1)/blockSize)*blockSize;
    densityKernel->execute(threads, blockSize);
    forceKernel->execute(threads, blockSize);
    return 0.0;
}

void CudaCalcEAMForceKernel::copyParametersToContext(ContextImpl& context, const EAMForce& force) {
    ContextSelector selector(cu);
    if (force.getNumParticles() != numParticles)
        throw OpenMMException("updateParametersInContext: The number of EAM particles has changed");
    uploadParameters(force);
}
