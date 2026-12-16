#ifndef OPENMM_EAMFORCEIMPL_H_
#define OPENMM_EAMFORCEIMPL_H_

#include "openmm/EAMForce.h"
#include "openmm/internal/ForceImpl.h"
#include "openmm/Kernel.h"
#include <map>
#include <string>
#include <vector>

namespace OpenMM {

/**
 * This is the internal implementation of EAMForce.
 */

class OPENMM_EXPORT_EAM EAMForceImpl : public ForceImpl {
public:
    EAMForceImpl(const EAMForce& owner);
    ~EAMForceImpl();
    void initialize(ContextImpl& context);
    const EAMForce& getOwner() const {
        return owner;
    }
    void updateContextState(ContextImpl& context, bool& forcesInvalid) {
        // This force field doesn't update the state directly.
    }
    double calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool includeEnergy, int groups);
    std::map<std::string, double> getDefaultParameters() {
        return {}; // This force field doesn't define any parameters.
    }
    std::vector<std::string> getKernelNames();
    void updateParametersInContext(ContextImpl& context);
private:
    const EAMForce& owner;
    Kernel kernel;
};

} // namespace OpenMM

#endif /*OPENMM_EAMFORCEIMPL_H_*/
