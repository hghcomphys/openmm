/**
 * This tests the CUDA implementation of EAMForce by comparing it to the reference implementation, for periodic
 * and non-periodic systems, for a force that acts on only a subset of the particles, and for each precision mode.
 */

#include "OpenMM.h"
#include "OpenMMEAM.h"
#include "CudaPlatform.h"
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
extern "C" void registerEAMCudaKernelFactories();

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
static void buildSystem(System& system, vector<Vec3>& positions, bool periodic, bool subset, int cells, bool triclinic) {
    const double a = 0.3615;
    EAMForce* eam = new EAMForce();
    setCopperParameters(*eam);
    eam->setUsesPeriodicBoundaryConditions(periodic);
    system.addForce(eam);
    if (periodic)
        if (triclinic) // Skewed by lattice vectors, so the periodic images are consistent with the lattice.
            system.setDefaultPeriodicBoxVectors(Vec3(cells*a, 0, 0), Vec3(2*a, cells*a, 0), Vec3(2*a, a, cells*a));
        else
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

static State compute(Platform& platform, const map<string, string>& properties, bool periodic, bool subset, int cells, bool triclinic) {
    System system;
    vector<Vec3> positions;
    buildSystem(system, positions, periodic, subset, cells, triclinic);
    VerletIntegrator integrator(0.001);
    Context context(system, integrator, platform, properties);
    context.setPositions(positions);
    return context.getState(State::Energy | State::Forces);
}

static void compare(bool periodic, bool subset, int cells, bool triclinic, const string& precision) {
    Platform& reference = Platform::getPlatformByName("Reference");
    Platform& cuda = Platform::getPlatformByName("CUDA");
    State expected = compute(reference, map<string, string>(), periodic, subset, cells, triclinic);
    map<string, string> properties;
    properties["Precision"] = precision;
    State state = compute(cuda, properties, periodic, subset, cells, triclinic);
    double tol = (precision == "double" ? 1e-8 : 1e-4);
    ASSERT_EQUAL_TOL(expected.getPotentialEnergy(), state.getPotentialEnergy(), tol);
    double norm = 0;
    for (auto& f : expected.getForces())
        norm = max(norm, sqrt(f.dot(f)));
    for (int i = 0; i < (int) expected.getForces().size(); i++)
        ASSERT_EQUAL_VEC(expected.getForces()[i], state.getForces()[i], tol*norm);
}

int main(int argc, char* argv[]) {
    try {
        registerEAMReferenceKernelFactories();
        registerEAMCudaKernelFactories();
        string precision = (argc > 1 ? argv[1] : "single");
        // Small systems have fewer than three neighbor grid cells per dimension, larger ones exercise the full grid.
        for (int cells : {4, 8})
            for (bool periodic : {false, true})
                for (bool subset : {false, true})
                    compare(periodic, subset, cells, false, precision);
        compare(true, false, 6, true, precision);
        compare(true, true, 6, true, precision);
    }
    catch(const exception& e) {
        cout << "exception: " << e.what() << endl;
        return 1;
    }
    cout << "Done" << endl;
    return 0;
}
