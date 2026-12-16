/**
 * This tests the CPU implementation of EAMForce by comparing it to the reference implementation, for periodic
 * and non-periodic systems, for a force that acts on only a subset of the particles, and for different numbers
 * of threads.
 */

#include "OpenMM.h"
#include "OpenMMEAM.h"
#include "CpuPlatform.h"
#include "openmm/internal/AssertionUtilities.h"
#include "sfmt/SFMT.h"
#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace OpenMM;
using namespace std;

extern "C" void registerEAMReferenceKernelFactories();
extern "C" void registerEAMCPUKernelFactories();

// Cu parameters from the literature in eV and Angstrom, converted to kJ/mol and nm.
static const double EV = 96.48533212;

static void setCopperParameters(EAMForce& force) {
    double s[5];
    double c[5] = {10.18724, -12.82033, 6.176587, -1.341391, 0.109842};
    for (int k = 0; k < 5; k++)
        s[k] = c[k]*EV*pow(10.0, k+2);
    force.setParameters(0.391865*EV*10, -0.881096*10, 0.429, s[0], s[1], s[2], s[3], s[4], 0.432);
}

/**
 * Build a distorted fcc lattice.  If subset is true, only every other particle is added to the EAMForce, and
 * the others are free particles that do not interact with it.
 */
static void buildSystem(System& system, vector<Vec3>& positions, bool periodic, bool subset) {
    const int cells = 4;
    const double a = 0.3615;
    EAMForce* eam = new EAMForce();
    setCopperParameters(*eam);
    eam->setUsesPeriodicBoundaryConditions(periodic);
    system.addForce(eam);
    if (periodic)
        system.setDefaultPeriodicBoxVectors(Vec3(cells*a, 0, 0), Vec3(0, cells*a, 0), Vec3(0, 0, cells*a));
    vector<Vec3> basis = {Vec3(0, 0, 0), Vec3(0, 0.5, 0.5), Vec3(0.5, 0, 0.5), Vec3(0.5, 0.5, 0)};
    OpenMM_SFMT::SFMT sfmt;
    init_gen_rand(0, sfmt);
    for (int i = 0; i < cells; i++)
        for (int j = 0; j < cells; j++)
            for (int k = 0; k < cells; k++)
                for (auto& b : basis) {
                    system.addParticle(63.546);
                    if (!subset || system.getNumParticles()%2 == 0)
                        eam->addParticle(system.getNumParticles()-1);
                    Vec3 p = (Vec3(i, j, k)+b)*a;
                    for (int m = 0; m < 3; m++)
                        p[m] += 0.02*(genrand_real2(sfmt)-0.5);
                    // Push some particles out of the periodic box to check that they are wrapped correctly.
                    if (periodic && system.getNumParticles()%7 == 0)
                        p += Vec3(cells*a, -cells*a, 0);
                    positions.push_back(p);
                }
}

static State compute(Platform& platform, const map<string, string>& properties, bool periodic, bool subset) {
    System system;
    vector<Vec3> positions;
    buildSystem(system, positions, periodic, subset);
    VerletIntegrator integrator(0.001);
    Context context(system, integrator, platform, properties);
    context.setPositions(positions);
    return context.getState(State::Energy | State::Forces);
}

static void compare(bool periodic, bool subset, const string& threads) {
    Platform& reference = Platform::getPlatformByName("Reference");
    Platform& cpu = Platform::getPlatformByName("CPU");
    cout << "ref " << periodic << subset << threads << endl;
    State expected = compute(reference, map<string, string>(), periodic, subset);
    map<string, string> properties;
    properties["Threads"] = threads;
    cout << "cpu" << endl;
    State state = compute(cpu, properties, periodic, subset);

    // The CPU platform stores positions and forces in single precision.

    ASSERT_EQUAL_TOL(expected.getPotentialEnergy(), state.getPotentialEnergy(), 1e-5);
    double norm = 0;
    for (auto& f : expected.getForces())
        norm = max(norm, sqrt(f.dot(f)));
    for (int i = 0; i < (int) expected.getForces().size(); i++)
        ASSERT_EQUAL_VEC(expected.getForces()[i], state.getForces()[i], 1e-4*norm);
}

int main() {
    try {
        Platform::registerPlatform(new CpuPlatform());
        registerEAMReferenceKernelFactories();
        registerEAMCPUKernelFactories();
        for (string threads : {"1", "4"})
            for (bool periodic : {false, true})
                for (bool subset : {false, true})
                    compare(periodic, subset, threads);
    }
    catch(const exception& e) {
        cout << "exception: " << e.what() << endl;
        return 1;
    }
    cout << "Done" << endl;
    return 0;
}
