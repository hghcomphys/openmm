#include "CpuEAMKernels.h"
#include "ReferenceForce.h"
#include "ReferencePlatform.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include <cmath>

using namespace OpenMM;
using namespace std;

static const Vec3* extractBoxVectors(ContextImpl& context) {
    ReferencePlatform::PlatformData* data = reinterpret_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
    return data->periodicBoxVectors;
}

void CpuCalcEAMForceKernel::copyParameters(const EAMForce& force) {
    force.getParameters(A, B, c, c0, c1, c2, c3, c4, d);
    cutoff = force.getCutoffDistance();
}

void CpuCalcEAMForceKernel::initialize(const System& system, const EAMForce& force) {
    particles.resize(force.getNumParticles());
    for (int i = 0; i < force.getNumParticles(); i++)
        force.getParticleParameters(i, particles[i]);
    noExclusions.resize(particles.size());
    copyParameters(force);
    periodic = force.usesPeriodicBoundaryConditions();
    data.isPeriodic |= periodic;
}

void CpuCalcEAMForceKernel::copyParametersToContext(ContextImpl& context, const EAMForce& force) {
    if (force.getNumParticles() != particles.size())
        throw OpenMMException("updateParametersInContext: The number of EAM particles has changed");
    for (int i = 0; i < force.getNumParticles(); i++)
        force.getParticleParameters(i, particles[i]);
    copyParameters(force);
}

double CpuCalcEAMForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    int numParticles = particles.size();
    if (numParticles == 0)
        return 0.0;
    boxVectors = extractBoxVectors(context);
    if (periodic && (boxVectors[0][0] < 2*cutoff || boxVectors[1][1] < 2*cutoff || boxVectors[2][2] < 2*cutoff))
        throw OpenMMException("EAMForce: The periodic box size has decreased to less than twice the cutoff distance");

    // Find all pairs within the cutoff among the particles belonging to this force.
    // We use the indices parameter to point to our subset of particles.

    ThreadPool& threads = data.threads;
    neighborList.computeNeighborList(numParticles, data.posq, noExclusions, boxVectors, periodic, cutoff, threads, &particles);

    int numThreads = threads.getNumThreads();
    this->includeForces = includeForces;
    threadPairs.resize(numThreads);
    threadRho.resize(numThreads);
    threadEnergy.resize(numThreads);
    dFdrho.resize(numParticles);
    atomicCounter = 0;
    threads.execute([&] (ThreadPool& threads, int threadIndex) { threadExecute(threads, threadIndex); });
    threads.waitForThreads();
    double energy = 0.0;
    for (int i = 0; i < numThreads; i++)
        energy += threadEnergy[i];
    return energy;
}

void CpuCalcEAMForceKernel::threadExecute(ThreadPool& threads, int threadIndex) {
    int numParticles = particles.size();
    int numThreads = threads.getNumThreads();
    const float* posq = &data.posq[0];
    double A2 = A*A;
    double B2 = B*B;
    vector<Pair>& pairs = threadPairs[threadIndex];
    vector<double>& rho = threadRho[threadIndex];
    pairs.clear();
    rho.assign(numParticles, 0.0);

    // Find the pairs within the cutoff, and accumulate this thread's share of the electron densities:
    // rho_i = sum_j phi(r_ij), phi(r) = A^2 (r-d)^2 (1 + B^2 (r-d)^2).

    const int blockSize = neighborList.getBlockSize();
    while (true) {
        int blockIndex = atomicCounter++;
        if (blockIndex >= neighborList.getNumBlocks())
            break;
        const int32_t* blockAtom = &neighborList.getSortedAtoms()[blockSize*blockIndex];
        const vector<int>& neighbors = neighborList.getBlockNeighbors(blockIndex);
        const auto& exclusions = neighborList.getBlockExclusions(blockIndex);
        for (int i = 0; i < (int) neighbors.size(); i++) {
            int first = neighbors[i];
            const float* p1 = &posq[4*particles[first]];
            Vec3 pos1(p1[0], p1[1], p1[2]);
            for (int k = 0; k < blockSize; k++) {
                if ((exclusions[i] & (1<<k)) != 0)
                    continue;
                int second = blockAtom[k];
                const float* p2 = &posq[4*particles[second]];
                Vec3 pos2(p2[0], p2[1], p2[2]);
                Vec3 delta = (periodic ? ReferenceForce::getDeltaRPeriodic(pos1, pos2, boxVectors) : pos2-pos1);
                double r2 = delta.dot(delta);
                if (r2 >= cutoff*cutoff)
                    continue;
                double r = sqrt(r2);
                pairs.push_back({first, second, delta, r});
                if (r < d) {
                    double dr = r-d;
                    double dr2 = dr*dr;
                    double phi = A2*dr2*(1.0+B2*dr2);
                    rho[first] += phi;
                    rho[second] += phi;
                }
            }
        }
    }
    threads.syncThreads();

    // Combine the densities from all the threads, then compute the embedding energy F(rho) = -sqrt(rho)
    // and its derivative dF/drho for this thread's share of the particles.

    double energy = 0.0;
    int start = threadIndex*numParticles/numThreads;
    int end = (threadIndex+1)*numParticles/numThreads;
    for (int i = start; i < end; i++) {
        double total = 0.0;
        for (int t = 0; t < numThreads; t++)
            total += threadRho[t][i];
        if (total > 0.0) {
            double root = sqrt(total);
            energy -= root;
            dFdrho[i] = -0.5/root;
        }
        else
            dFdrho[i] = 0.0;
    }
    threads.syncThreads();

    // Pair potential V(r) = (r-c)^2 (c0 + c1 r + c2 r^2 + c3 r^3 + c4 r^4), plus the forces.

    float* forces = &data.threadForce[threadIndex][0];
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
            float* f1 = &forces[4*particles[p.i]];
            float* f2 = &forces[4*particles[p.j]];
            for (int k = 0; k < 3; k++) {
                f1[k] += (float) f[k];
                f2[k] -= (float) f[k];
            }
        }
    }
    threadEnergy[threadIndex] = energy;
}
