#include "openmm/EAMForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/AssertionUtilities.h"
#include "openmm/internal/EAMForceImpl.h"
#include <algorithm>

using namespace OpenMM;
using namespace std;

EAMForce::EAMForce() : A(0), B(0), c(0), c0(0), c1(0), c2(0), c3(0), c4(0), d(0), usePeriodic(false) {
}

int EAMForce::getNumParticles() const {
    return particles.size();
}

int EAMForce::addParticle(int particle) {
    particles.push_back(particle);
    return particles.size()-1;
}

void EAMForce::getParticleParameters(int index, int& particle) const {
    ASSERT_VALID_INDEX(index, particles);
    particle = particles[index];
}

void EAMForce::setParticleParameters(int index, int particle) {
    ASSERT_VALID_INDEX(index, particles);
    particles[index] = particle;
}

void EAMForce::setParameters(double A, double B, double c, double c0, double c1, double c2, double c3, double c4, double d) {
    if (c <= 0 || d <= 0)
        throw OpenMMException("EAMForce: the cutoffs c and d must be positive");
    this->A = A;
    this->B = B;
    this->c = c;
    this->c0 = c0;
    this->c1 = c1;
    this->c2 = c2;
    this->c3 = c3;
    this->c4 = c4;
    this->d = d;
}

void EAMForce::getParameters(double& A, double& B, double& c, double& c0, double& c1, double& c2, double& c3, double& c4, double& d) const {
    A = this->A;
    B = this->B;
    c = this->c;
    c0 = this->c0;
    c1 = this->c1;
    c2 = this->c2;
    c3 = this->c3;
    c4 = this->c4;
    d = this->d;
}

double EAMForce::getCutoffDistance() const {
    return max(c, d);
}

void EAMForce::setUsesPeriodicBoundaryConditions(bool periodic) {
    usePeriodic = periodic;
}

bool EAMForce::usesPeriodicBoundaryConditions() const {
    return usePeriodic;
}

ForceImpl* EAMForce::createImpl() const {
    return new EAMForceImpl(*this);
}

void EAMForce::updateParametersInContext(Context& context) {
    dynamic_cast<EAMForceImpl&>(getImplInContext(context)).updateParametersInContext(getContextImpl(context));
}
