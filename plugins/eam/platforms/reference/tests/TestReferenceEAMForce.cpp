/**
 * This tests the reference implementation of EAMForce: forces are compared to finite differences of the
 * energy, and the energy is compared to a brute-force O(N^2) evaluation of the potential.
 */

#include "OpenMM.h"
#include "OpenMMEAM.h"
#include "openmm/internal/AssertionUtilities.h"
#include "sfmt/SFMT.h"
#include <cmath>
#include <iostream>
#include <vector>

using namespace OpenMM;
using namespace std;

extern "C" void registerEAMReferenceKernelFactories();

// Cu parameters from the literature in eV and Angstrom, converted to kJ/mol and nm.
static const double EV = 96.48533212;

static void setCopperParameters(EAMForce& force) {
    double s[5];
    double c[5] = {10.18724, -12.82033, 6.176587, -1.341391, 0.109842};
    for (int k = 0; k < 5; k++)
        s[k] = c[k]*EV*pow(10.0, k+2);
    force.setParameters(0.391865*EV*10, -0.881096*10, 0.429, s[0], s[1], s[2], s[3], s[4], 0.432);
}

static double bruteForceEnergy(const EAMForce& eam, const vector<Vec3>& pos, const Vec3* box) {
    double A, B, c, c0, c1, c2, c3, c4, d;
    eam.getParameters(A, B, c, c0, c1, c2, c3, c4, d);
    int n = pos.size();
    vector<double> rho(n, 0.0);
    double energy = 0;
    for (int i = 0; i < n; i++)
        for (int j = i+1; j < n; j++) {
            Vec3 delta = pos[j]-pos[i];
            if (box != NULL)
                for (int k = 0; k < 3; k++)
                    delta[k] -= box[k][k]*floor(delta[k]/box[k][k]+0.5);
            double r = sqrt(delta.dot(delta));
            if (r < c)
                energy += (r-c)*(r-c)*(c0+r*(c1+r*(c2+r*(c3+r*c4))));
            if (r < d) {
                double phi = A*A*(r-d)*(r-d)*(1+B*B*(r-d)*(r-d));
                rho[i] += phi;
                rho[j] += phi;
            }
        }
    for (int i = 0; i < n; i++)
        energy -= sqrt(rho[i]);
    return energy;
}

static void checkSystem(bool periodic) {
    const int cells = 3;
    const double a = 0.3615;
    Platform& platform = Platform::getPlatformByName("Reference");
    System system;
    EAMForce* eam = new EAMForce();
    setCopperParameters(*eam);
    eam->setUsesPeriodicBoundaryConditions(periodic);
    system.addForce(eam);
    if (periodic)
        system.setDefaultPeriodicBoxVectors(Vec3(cells*a, 0, 0), Vec3(0, cells*a, 0), Vec3(0, 0, cells*a));

    // A distorted fcc lattice (a non-periodic system is just a cluster of the same atoms).

    vector<Vec3> basis = {Vec3(0, 0, 0), Vec3(0, 0.5, 0.5), Vec3(0.5, 0, 0.5), Vec3(0.5, 0.5, 0)};
    vector<Vec3> positions;
    OpenMM_SFMT::SFMT sfmt;
    init_gen_rand(0, sfmt);
    for (int i = 0; i < cells; i++)
        for (int j = 0; j < cells; j++)
            for (int k = 0; k < cells; k++)
                for (auto& b : basis) {
                    system.addParticle(63.546);
                    eam->addParticle(system.getNumParticles()-1);
                    Vec3 p = (Vec3(i, j, k)+b)*a;
                    for (int m = 0; m < 3; m++)
                        p[m] += 0.02*(genrand_real2(sfmt)-0.5);
                    positions.push_back(p);
                }
    VerletIntegrator integrator(0.001);
    Context context(system, integrator, platform);
    context.setPositions(positions);
    State state = context.getState(State::Energy | State::Forces);

    // Compare the energy to the brute force evaluation.

    Vec3 box[3];
    system.getDefaultPeriodicBoxVectors(box[0], box[1], box[2]);
    ASSERT_EQUAL_TOL(bruteForceEnergy(*eam, positions, periodic ? box : NULL), state.getPotentialEnergy(), 1e-9);

    // The net force must vanish.

    Vec3 total;
    for (auto& f : state.getForces())
        total += f;
    Vec3 zero;
    ASSERT_EQUAL_VEC(zero, total, 1e-6);

    // Compare the forces to finite differences of the energy.

    double norm = 0;
    for (auto& f : state.getForces())
        norm += f.dot(f);
    norm = sqrt(norm);
    const double step = 1e-4/norm;
    vector<Vec3> p1(positions), p2(positions);
    for (int i = 0; i < (int) positions.size(); i++)
        p1[i] -= state.getForces()[i]*step, p2[i] += state.getForces()[i]*step;
    context.setPositions(p1);
    double e1 = context.getState(State::Energy).getPotentialEnergy();
    context.setPositions(p2);
    double e2 = context.getState(State::Energy).getPotentialEnergy();
    ASSERT_EQUAL_TOL(norm, (e1-e2)/(2*step*norm), 1e-4);
}

int main() {
    try {
        registerEAMReferenceKernelFactories();
        checkSystem(false);
        checkSystem(true);
    }
    catch(const exception& e) {
        cout << "exception: " << e.what() << endl;
        return 1;
    }
    cout << "Done" << endl;
    return 0;
}
