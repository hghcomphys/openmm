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
    numActive = 0;
    for (int i = 0; i < force.getNumParticles(); i++) {
        int particle;
        force.getParticleParameters(i, particle);
        if (flagValues[particle] == 0)
            numActive++;
        flagValues[particle] = 1;
    }
    flags.upload(flagValues);
}

namespace {
class EAMSortTrait : public ComputeSortImpl::SortTrait {
    int getDataSize() const {return 8;}
    int getKeySize() const {return 4;}
    const char* getDataType() const {return "int2";}
    const char* getKeyType() const {return "int";}
    const char* getMinKey() const {return "(-2147483647-1)";}
    const char* getMaxKey() const {return "2147483647";}
    const char* getMaxValue() const {return "make_int2(2147483647, 2147483647)";}
    const char* getSortKey() const {return "value.y";}
};
}

void CudaCalcEAMForceKernel::initialize(const System& system, const EAMForce& force) {
    ContextSelector selector(cu);
    numParticles = force.getNumParticles();
    periodic = force.usesPeriodicBoundaryConditions();
    int elementSize = (cu.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
    int paddedAtoms = cu.getPaddedNumAtoms();
    params.initialize(cu, 10, elementSize, "eamParams");
    flags.initialize<int>(cu, paddedAtoms, "eamFlags");
    uploadParameters(force);

    // The cell grid has at most this many cells, so memory use is proportional to the number of particles.
    int numAtoms = cu.getNumAtoms();
    maxCells = 2*numParticles+64;
    dFdrho.initialize(cu, paddedAtoms, elementSize, "eamDFdRho");
    gridInt.initialize<int>(cu, 4, "eamGridInt");
    gridReal.initialize(cu, 6, elementSize, "eamGridReal");
    sortData.initialize<mm_int2>(cu, numAtoms, "eamSortData");
    cellStart.initialize<int>(cu, maxCells+1, "eamCellStart");
    cellEnd.initialize<int>(cu, maxCells+1, "eamCellEnd");
    sortedPos.initialize(cu, paddedAtoms, 4*elementSize, "eamSortedPos");
    sortedIndex.initialize<int>(cu, paddedAtoms, "eamSortedIndex");
    sort = cu.createSort(new EAMSortTrait(), numAtoms);

    blockSize = 128;
    const int gridBlockSize = 512;
    map<string, string> defines;
    defines["GRID_BLOCK_SIZE"] = cu.intToString(gridBlockSize);
    if (periodic)
        defines["USE_PERIODIC"] = "1";
    ComputeProgram program = cu.compileProgram(CudaEAMKernelSources::eam, defines);
    gridKernel = program->createKernel("buildEAMGrid");
    assignKernel = program->createKernel("assignEAMCells");
    rangeKernel = program->createKernel("findEAMCellRanges");
    densityKernel = program->createKernel("computeEAMDensity");
    forceKernel = program->createKernel("computeEAMForces");
    gridKernel->addArg(numAtoms);
    gridKernel->addArg(cu.getPosq());
    gridKernel->addArg(cu.getAtomIndexArray());
    gridKernel->addArg(flags);
    gridKernel->addArg(params);
    gridKernel->addArg(gridInt);
    gridKernel->addArg(gridReal);
    gridKernel->addArg(maxCells);
    for (int i = 0; i < 5; i++)
        gridKernel->addArg();
    assignKernel->addArg(numAtoms);
    assignKernel->addArg(maxCells);
    assignKernel->addArg(cu.getPosq());
    assignKernel->addArg(cu.getAtomIndexArray());
    assignKernel->addArg(flags);
    assignKernel->addArg(gridInt);
    assignKernel->addArg(gridReal);
    assignKernel->addArg(sortData);
    assignKernel->addArg(cellStart);
    assignKernel->addArg(cellEnd);
    for (int i = 0; i < 5; i++)
        assignKernel->addArg();
    rangeKernel->addArg(numActive);
    rangeKernel->addArg(cu.getPosq());
    rangeKernel->addArg(sortData);
    rangeKernel->addArg(cellStart);
    rangeKernel->addArg(cellEnd);
    rangeKernel->addArg(sortedPos);
    rangeKernel->addArg(sortedIndex);
    densityKernel->addArg(numActive);
    densityKernel->addArg(sortedPos);
    densityKernel->addArg(cellStart);
    densityKernel->addArg(cellEnd);
    densityKernel->addArg(gridInt);
    densityKernel->addArg(gridReal);
    densityKernel->addArg(params);
    densityKernel->addArg(dFdrho);
    densityKernel->addArg();
    for (int i = 0; i < 5; i++)
        densityKernel->addArg();
    forceKernel->addArg(numActive);
    forceKernel->addArg(cu.getPaddedNumAtoms());
    forceKernel->addArg(sortedPos);
    forceKernel->addArg(sortedIndex);
    forceKernel->addArg(cellStart);
    forceKernel->addArg(cellEnd);
    forceKernel->addArg(gridInt);
    forceKernel->addArg(gridReal);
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
    densityKernel->setArg(8, cu.getEnergyBuffer());
    forceKernel->setArg(10, cu.getLongForceBuffer());
    forceKernel->setArg(11, cu.getEnergyBuffer());
    setBoxArgs(cu, gridKernel, 8);
    setBoxArgs(cu, assignKernel, 10);
    setBoxArgs(cu, densityKernel, 9);
    setBoxArgs(cu, forceKernel, 12);
    int activeThreads = ((numActive+blockSize-1)/blockSize)*blockSize;
    int cellThreads = ((max(cu.getNumAtoms(), maxCells+1)+blockSize-1)/blockSize)*blockSize;
    gridKernel->execute(512, 512);
    assignKernel->execute(cellThreads, blockSize);
    sort->sort(sortData);
    rangeKernel->execute(activeThreads, blockSize);
    densityKernel->execute(activeThreads, blockSize);
    forceKernel->execute(activeThreads, blockSize);
    return 0.0;
}

void CudaCalcEAMForceKernel::copyParametersToContext(ContextImpl& context, const EAMForce& force) {
    ContextSelector selector(cu);
    if (force.getNumParticles() != numParticles)
        throw OpenMMException("updateParametersInContext: The number of EAM particles has changed");
    uploadParameters(force);
}
