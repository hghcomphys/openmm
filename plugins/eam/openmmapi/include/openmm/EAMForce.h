#ifndef OPENMM_EAMFORCE_H_
#define OPENMM_EAMFORCE_H_

#include "openmm/Context.h"
#include "openmm/Force.h"
#include <vector>
#include "internal/windowsExportEAM.h"

namespace OpenMM {

/**
 * This class implements the extended Finnis-Sinclair (EAM-like) many-body potential for single-species
 * bcc and fcc metals described in Dai, Li and Wang, J. Phys.: Condens. Matter 18, 4527 (2006)
 * (DOI: 10.1088/0953-8984/18/19/008).  The energy of a set of particles is
 *
 * <tt>E = sum_{i<j} V(r_ij) - sum_i sqrt(rho_i),    rho_i = sum_{j!=i} phi(r_ij)</tt>
 *
 * with the pair potential and electron density functions
 *
 * <tt>V(r)   = (r-c)^2 (c0 + c1 r + c2 r^2 + c3 r^3 + c4 r^4)    for r < c, zero otherwise</tt><br>
 * <tt>phi(r) = A^2 (r-d)^2 (1 + B^2 (r-d)^2)                      for r < d, zero otherwise</tt>
 *
 * To use this class, create an EAMForce, call setParameters() to define the potential, then call addParticle()
 * once for each particle in the System that should interact through it.  All particles added to one EAMForce
 * are of the same species; alloys and multiple species are not supported.
 *
 * All quantities use OpenMM's standard units: lengths in nm and energies in kJ/mol.  Consequently the
 * electron density rho has units of (kJ/mol)^2, A has units of (kJ/mol)/nm, B has units of 1/nm and the
 * coefficient ck has units of (kJ/mol)/nm^(k+2).  When taking parameters from a paper tabulated in eV and
 * Angstroms, multiply c and d by 0.1, B by 10, A by 96.485332*10 and ck by 96.485332*10^(k+2).
 *
 * The force is always evaluated up to the distance getCutoffDistance(), which is max(c, d).
 */

class OPENMM_EXPORT_EAM EAMForce : public Force {
public:
    /**
     * Create an EAMForce.  All parameters are initially zero and must be set with setParameters().
     */
    EAMForce();
    /**
     * Get the number of particles this force acts on.
     */
    int getNumParticles() const;
    /**
     * Add a particle to the force.
     *
     * @param particle   the index of the particle within the System
     * @return the index of the particle that was added to this force
     */
    int addParticle(int particle);
    /**
     * Get the System index of a particle that was added to this force.
     *
     * @param index      the index of the particle within this force
     * @param particle   the index of the particle within the System
     */
    void getParticleParameters(int index, int& particle) const;
    /**
     * Set the index of a particle within this force.
     *
     * @param index      the index of the particle within this force
     * @param particle   the index of the particle within the System
     */
    void setParticleParameters(int index, int particle);
    /**
     * Set the parameters of the potential.
     *
     * @param A    the amplitude of the electron density function (kJ/mol/nm)
     * @param B    the quartic coefficient of the electron density function (1/nm)
     * @param c    the cutoff of the pair potential (nm)
     * @param c0   polynomial coefficient of the pair potential (kJ/mol/nm^2)
     * @param c1   polynomial coefficient of the pair potential (kJ/mol/nm^3)
     * @param c2   polynomial coefficient of the pair potential (kJ/mol/nm^4)
     * @param c3   polynomial coefficient of the pair potential (kJ/mol/nm^5)
     * @param c4   polynomial coefficient of the pair potential (kJ/mol/nm^6)
     * @param d    the cutoff of the electron density function (nm)
     */
    void setParameters(double A, double B, double c, double c0, double c1, double c2, double c3, double c4, double d);
    /**
     * Get the parameters of the potential.  See setParameters() for their meaning and units.
     */
    void getParameters(double& A, double& B, double& c, double& c0, double& c1, double& c2, double& c3, double& c4, double& d) const;
    /**
     * Get the distance beyond which particles do not interact, max(c, d).
     */
    double getCutoffDistance() const;
    /**
     * Set whether this force should apply periodic boundary conditions when calculating displacements.
     * If true, the periodic box must be at least twice getCutoffDistance() wide in each direction.
     */
    void setUsesPeriodicBoundaryConditions(bool periodic);
    /**
     * Returns whether or not this force makes use of periodic boundary conditions.
     */
    bool usesPeriodicBoundaryConditions() const;
    /**
     * Update the per-particle and potential parameters in a Context to match those stored in this Force object.
     * This method provides an efficient method to update certain parameters in an existing Context without
     * needing to reinitialize it.  The number of particles cannot be changed this way.
     */
    void updateParametersInContext(Context& context);
protected:
    ForceImpl* createImpl() const;
private:
    std::vector<int> particles;
    double A, B, c, c0, c1, c2, c3, c4, d;
    bool usePeriodic;
};

} // namespace OpenMM

#endif /*OPENMM_EAMFORCE_H_*/
