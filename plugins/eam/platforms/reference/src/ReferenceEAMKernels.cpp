#include "ReferenceEAMKernels.h"
#include "ReferenceForce.h"
#include "ReferenceNeighborList.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include <cmath>
#include <set>

using namespace OpenMM;
using namespace std;

static vector<Vec3>& extractPositions(ContextImpl& context) {
    ReferencePlatform::PlatformData* data = reinterpret_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
    return *data->positions;
}

static vector<Vec3>& extractForces(ContextImpl& context) {
    ReferencePlatform::PlatformData* data = reinterpret_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
    return *data->forces;
}

static Vec3* extractBoxVectors(ContextImpl& context) {
    ReferencePlatform::PlatformData* data = reinterpret_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
    return data->periodicBoxVectors;
}

void ReferenceCalcEAMForceKernel::copyParameters(const EAMForce& force) {
    force.getParameters(A, B, c, c0, c1, c2, c3, c4, d);
    cutoff = force.getCutoffDistance();
}

void ReferenceCalcEAMForceKernel::initialize(const System& system, const EAMForce& force) {
    particles.resize(force.getNumParticles());
    for (int i = 0; i < force.getNumParticles(); i++)
        force.getParticleParameters(i, particles[i]);
    copyParameters(force);
    periodic = force.usesPeriodicBoundaryConditions();
}

void ReferenceCalcEAMForceKernel::copyParametersToContext(ContextImpl& context, const EAMForce& force) {
    if (force.getNumParticles() != particles.size())
        throw OpenMMException("updateParametersInContext: The number of EAM particles has changed");
    for (int i = 0; i < force.getNumParticles(); i++)
        force.getParticleParameters(i, particles[i]);
    copyParameters(force);
}

double ReferenceCalcEAMForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    vector<Vec3>& allPos = extractPositions(context);
    vector<Vec3>& allForce = extractForces(context);
    Vec3* box = extractBoxVectors(context);
    int numParticles = particles.size();
    if (periodic && (box[0][0] < 2*cutoff || box[1][1] < 2*cutoff || box[2][2] < 2*cutoff))
        throw OpenMMException("EAMForce: The periodic box size has decreased to less than twice the cutoff distance");

    // Gather the particles belonging to this force and find all pairs within the cutoff.

    vector<Vec3> pos(numParticles);
    for (int i = 0; i < numParticles; i++)
        pos[i] = allPos[particles[i]];
    NeighborList neighbors;
    vector<set<int> > exclusions(numParticles);
    computeNeighborListVoxelHash(neighbors, numParticles, pos, exclusions, box, periodic, cutoff);

    struct Pair {
        int i, j;
        Vec3 delta; // pos[j]-pos[i]
        double r;
    };
    vector<Pair> pairs;
    pairs.reserve(neighbors.size());
    for (auto& n : neighbors) {
        Vec3 delta = (periodic ? ReferenceForce::getDeltaRPeriodic(pos[n.first], pos[n.second], box) : ReferenceForce::getDeltaR(pos[n.first], pos[n.second]));
        double r2 = delta.dot(delta);
        if (r2 < cutoff*cutoff)
            pairs.push_back({(int) n.first, (int) n.second, delta, sqrt(r2)});
    }

    // Electron densities: rho_i = sum_j phi(r_ij), phi(r) = A^2 (r-d)^2 (1 + B^2 (r-d)^2).

    double A2 = A*A;
    double B2 = B*B;
    vector<double> rho(numParticles, 0.0);
    for (auto& p : pairs) {
        if (p.r < d) {
            double dr = p.r-d;
            double dr2 = dr*dr;
            double phi = A2*dr2*(1.0+B2*dr2);
            rho[p.i] += phi;
            rho[p.j] += phi;
        }
    }

    // Embedding energy F(rho) = -sqrt(rho), and its derivative dF/drho.

    double energy = 0.0;
    vector<double> dFdrho(numParticles, 0.0);
    for (int i = 0; i < numParticles; i++) {
        if (rho[i] > 0.0) {
            double root = sqrt(rho[i]);
            energy -= root;
            dFdrho[i] = -0.5/root;
        }
    }

    // Pair potential V(r) = (r-c)^2 (c0 + c1 r + c2 r^2 + c3 r^3 + c4 r^4), plus the forces.

    for (auto& p : pairs) {
        double r = p.r;
        double dEdr = 0.0;
        if (r < c) {
            double dr = r-c;
            double r2 = r*r;
            double r3 = r2*r;
            double poly = c0 + c1*r + c2*r2 + c3*r3 + c4*r2*r2;
            double dpoly = c1 + 2.0*c2*r + 3.0*c3*r2 + 4.0*c4*r3;
            energy += dr*dr*poly;
            dEdr += dr*(2.0*poly + dr*dpoly);
        }
        if (r < d) {
            double dr = r-d;
            double dr2 = dr*dr;
            double dphi = A2*dr*(2.0 + 4.0*B2*dr2);
            dEdr += (dFdrho[p.i]+dFdrho[p.j])*dphi;
        }
        if (includeForces) {
            Vec3 f = p.delta*(dEdr/r); // force on particle i
            allForce[particles[p.i]] += f;
            allForce[particles[p.j]] -= f;
        }
    }
    return energy;
}
