// -----------------------------------------------------------------------------
//                 OpenMM HelloMetal example in C++
// -----------------------------------------------------------------------------
// This program demonstrates a molecular dynamics simulation of a bulk metal,
// copper (fcc) or iron (bcc), using the EAM plugin (EAMForce), an extended
// Finnis-Sinclair potential (Dai, Li and Wang, J. Phys.: Condens. Matter 18,
// 4527 (2006)).  It needs the OpenMMEAM library and the EAM platform plugins
// (OpenMMEAMReference, OpenMMEAMCPU, OpenMMEAMCUDA), which are loaded together
// with the other platform plugins.
//
// Usage: HelloMetal [Cu|Fe] [cells=6] [temperature(K)=300] [steps=10000] [pressure(bar)=1]
//
// The metal is simulated in a periodic cubic box of cells x cells x cells unit
// cells.  By default a Monte Carlo barostat at 1 bar is added (NPT).  Give a
// different pressure to change it, or a negative pressure to disable the
// barostat and keep the volume fixed (NVT).  OpenMM automatically selects the
// best available platform that supports EAM; set OPENMM_DEFAULT_PLATFORM to
// override it.
// Thermodynamic data is printed to stdout and the trajectory is written to
// <metal>.xyz in Angstroms.
// -----------------------------------------------------------------------------

#include "OpenMM.h"
#include "OpenMMEAM.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Parameters of the potential in the units of the original publication:
// energies in eV, lengths in Angstrom.  ck has units eV/A^(k+2), A has eV/A,
// B has 1/A.
struct Metal
{
    const char *symbol;
    double mass;         // g/mol
    double latticeConst; // A
    bool fcc;
    double A, B, c, c0, c1, c2, c3, c4, d;
};

static const Metal metals[] = {
    {"Cu", 63.546, 3.615, true, 0.391865, -0.881096, 4.29, 10.18724, -12.82033, 6.176587, -1.341391, 0.109842, 4.32},
    {"Fe", 55.845, 2.866, false, 0.931312, 0.0, 2.96, 26.27034, -24.40109, 6.957871, -0.303077, -0.085092, 4.05},
};

static const double EV_TO_KJ_PER_MOL = 96.48533212;
static const double ANGSTROM_TO_NM = 0.1;

// Convert the parameters from eV and Angstrom to OpenMM's kJ/mol and nm.
void setParameters(OpenMM::EAMForce &eam, const Metal &m)
{
    const double ck[5] = {m.c0, m.c1, m.c2, m.c3, m.c4};
    double s[5];
    for (int k = 0; k < 5; ++k)
        s[k] = ck[k] * EV_TO_KJ_PER_MOL * std::pow(1 / ANGSTROM_TO_NM, k + 2);
    eam.setParameters(m.A * EV_TO_KJ_PER_MOL / ANGSTROM_TO_NM, m.B / ANGSTROM_TO_NM,
                      m.c * ANGSTROM_TO_NM, s[0], s[1], s[2], s[3], s[4], m.d * ANGSTROM_TO_NM);
}

void writeXyzFrame(FILE *file, const char *symbol, const std::vector<OpenMM::Vec3> &posInNm, double timeInPs)
{
    fprintf(file, "%d\ntime = %.3f ps\n", (int)posInNm.size(), timeInPs);
    for (const OpenMM::Vec3 &p : posInNm)
        fprintf(file, "%s %12.5f %12.5f %12.5f\n", symbol, p[0] * 10, p[1] * 10, p[2] * 10);
}

void simulateMetal(const Metal &metal, int cells, double temperature, int steps, double pressureInBar)
{
    // Load any shared libraries containing plugins, such as the EAM kernels.
    OpenMM::Platform::loadPluginsFromDirectory(
        OpenMM::Platform::getDefaultPluginsDirectory());

    // Create the lattice: one EAM particle per atom in a cubic periodic box.
    const double a = metal.latticeConst * ANGSTROM_TO_NM;
    const double basisFcc[4][3] = {{0, 0, 0}, {0, .5, .5}, {.5, 0, .5}, {.5, .5, 0}};
    const double basisBcc[2][3] = {{0, 0, 0}, {.5, .5, .5}};
    const int numBasis = metal.fcc ? 4 : 2;

    OpenMM::System system;
    OpenMM::EAMForce *eam = new OpenMM::EAMForce();
    setParameters(*eam, metal);
    eam->setUsesPeriodicBoundaryConditions(true);
    system.addForce(eam);

    const double box = cells * a;
    if (box < 2 * eam->getCutoffDistance())
    {
        printf("EXCEPTION: box (%.3f nm) must be larger than twice the cutoff (%.3f nm), use more cells\n",
               box, 2 * eam->getCutoffDistance());
        exit(1);
    }
    system.setDefaultPeriodicBoxVectors(OpenMM::Vec3(box, 0, 0), OpenMM::Vec3(0, box, 0), OpenMM::Vec3(0, 0, box));

    std::vector<OpenMM::Vec3> initPosInNm;
    for (int i = 0; i < cells; ++i)
        for (int j = 0; j < cells; ++j)
            for (int k = 0; k < cells; ++k)
                for (int b = 0; b < numBasis; ++b)
                {
                    const double *s = metal.fcc ? basisFcc[b] : basisBcc[b];
                    initPosInNm.push_back(OpenMM::Vec3((i + s[0]) * a, (j + s[1]) * a, (k + s[2]) * a));
                    eam->addParticle(system.addParticle(metal.mass));
                }
    const int numAtoms = system.getNumParticles();

    if (pressureInBar >= 0)
        system.addForce(new OpenMM::MonteCarloBarostat(pressureInBar, temperature));

    OpenMM::LangevinMiddleIntegrator integrator(temperature, 1.0 /*1/ps*/, 0.002 /*ps*/);

    // Let OpenMM automatically choose the best available platform.
    OpenMM::Context context(system, integrator);
    // OpenMM::Context context(system, integrator, OpenMM:Platform::getPlatformByName("CUDA"));
    printf("# Using OpenMM platform %s, %d %s atoms\n",
           context.getPlatform().getName().c_str(), numAtoms, metal.symbol);

    context.setPositions(initPosInNm);
    context.setVelocitiesToTemperature(temperature);

    // The perfect crystal at 0 K gives the cohesive energy per atom.
    const double pe0 = context.getState(OpenMM::State::Energy).getPotentialEnergy();
    printf("# Perfect lattice energy: %.4f eV/atom\n", pe0 / numAtoms / EV_TO_KJ_PER_MOL);
    printf("# %8s %10s %12s %12s %12s %10s\n", "time/ps", "T/K", "PE/eV/atom", "KE/eV/atom", "TE/eV/atom", "rho/g/cm3");

    FILE *xyz = fopen((std::string(metal.symbol) + ".xyz").c_str(), "w");
    const int reportInterval = 100;
    for (int step = 0;; step += reportInterval)
    {
        OpenMM::State state = context.getState(OpenMM::State::Positions | OpenMM::State::Energy);
        OpenMM::Vec3 b0, b1, b2;
        state.getPeriodicBoxVectors(b0, b1, b2);
        const double volumeNm3 = b0[0] * b1[1] * b2[2];
        const double ke = state.getKineticEnergy();
        const double kB = 0.0083144626; // kJ/mol/K
        const double temp = 2 * ke / (3 * numAtoms * kB);
        const double density = numAtoms * metal.mass / volumeNm3 * 1.66053907e-3; // g/mol/nm^3 -> g/cm^3
        const double pe = state.getPotentialEnergy();
        printf("  %8.3f %10.2f %12.5f %12.5f %12.5f %10.4f\n", state.getTime(), temp,
               pe / numAtoms / EV_TO_KJ_PER_MOL,
               ke / numAtoms / EV_TO_KJ_PER_MOL,
               (pe + ke) / numAtoms / EV_TO_KJ_PER_MOL, density);
        if (xyz && step % (10 * reportInterval) == 0)
            writeXyzFrame(xyz, metal.symbol, state.getPositions(), state.getTime());
        if (step >= steps)
            break;
        integrator.step(reportInterval);
    }
    if (xyz)
        fclose(xyz);
}

int main(int argc, char **argv)
{
    try
    {
        const char *name = argc > 1 ? argv[1] : "Cu";
        int cells = argc > 2 ? atoi(argv[2]) : 6;
        double temperature = argc > 3 ? atof(argv[3]) : 300.0;
        int steps = argc > 4 ? atoi(argv[4]) : 10000;
        double pressure = argc > 5 ? atof(argv[5]) : 1.0;
        for (const Metal &m : metals)
        {
            if (!strcmp(name, m.symbol))
            {
                simulateMetal(m, cells, temperature, steps, pressure);
                return 0; // success!
            }
        }
        printf("Unknown metal '%s', use Cu or Fe\n", name);
        return 1;
    }
    // Catch and report usage and runtime errors detected by OpenMM and fail.
    catch (const std::exception &e)
    {
        printf("EXCEPTION: %s\n", e.what());
        return 1; // failure!
    }
}
