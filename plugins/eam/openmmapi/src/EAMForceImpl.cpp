#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/EAMForceImpl.h"
#include "openmm/EAMKernels.h"
#include <set>
#include <sstream>

using namespace OpenMM;
using namespace std;

EAMForceImpl::EAMForceImpl(const EAMForce& owner) : owner(owner) {
}

EAMForceImpl::~EAMForceImpl() {
}

void EAMForceImpl::initialize(ContextImpl& context) {
    kernel = context.getPlatform().createKernel(CalcEAMForceKernel::Name(), context);
    const System& system = context.getSystem();

    // Check for errors in the specification of particles and parameters.

    if (owner.getCutoffDistance() <= 0)
        throw OpenMMException("EAMForce: the potential parameters have not been set");
    set<int> usedParticles;
    for (int i = 0; i < owner.getNumParticles(); i++) {
        int particle;
        owner.getParticleParameters(i, particle);
        if (particle < 0 || particle >= system.getNumParticles()) {
            stringstream msg;
            msg << "EAMForce: Illegal particle index: ";
            msg << particle;
            throw OpenMMException(msg.str());
        }
        if (usedParticles.find(particle) != usedParticles.end()) {
            stringstream msg;
            msg << "EAMForce: Particle index is added twice: ";
            msg << particle;
            throw OpenMMException(msg.str());
        }
        usedParticles.insert(particle);
    }
    if (owner.usesPeriodicBoundaryConditions()) {
        Vec3 boxVectors[3];
        system.getDefaultPeriodicBoxVectors(boxVectors[0], boxVectors[1], boxVectors[2]);
        double minAllowedSize = 2*owner.getCutoffDistance();
        if (boxVectors[0][0] < minAllowedSize || boxVectors[1][1] < minAllowedSize || boxVectors[2][2] < minAllowedSize)
            throw OpenMMException("EAMForce: The periodic box size must be at least twice the cutoff distance max(c, d)");
    }
    kernel.getAs<CalcEAMForceKernel>().initialize(context.getSystem(), owner);
}

double EAMForceImpl::calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool includeEnergy, int groups) {
    if ((groups&(1<<owner.getForceGroup())) != 0)
        return kernel.getAs<CalcEAMForceKernel>().execute(context, includeForces, includeEnergy);
    return 0.0;
}

vector<string> EAMForceImpl::getKernelNames() {
    return {CalcEAMForceKernel::Name()};
}

void EAMForceImpl::updateParametersInContext(ContextImpl& context) {
    kernel.getAs<CalcEAMForceKernel>().copyParametersToContext(context, owner);
    context.systemChanged();
}
