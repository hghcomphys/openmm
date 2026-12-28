// params = {A^2, B^2, c, c0, c1, c2, c3, c4, d, cutoff}
#define PARAM_A2 params[0]
#define PARAM_B2 params[1]
#define PARAM_C params[2]
#define PARAM_D params[8]
#define PARAM_CUTOFF params[9]

inline DEVICE real3 eamDelta(real4 p1, real4 p2, real4 boxSize, real4 invBoxSize, real4 boxVecX, real4 boxVecY, real4 boxVecZ) {
    real3 delta = make_real3(p2.x-p1.x, p2.y-p1.y, p2.z-p1.z);
#ifdef USE_PERIODIC
    real scale3 = floor(delta.z*invBoxSize.z+(real) 0.5);
    delta.x -= scale3*boxVecZ.x;
    delta.y -= scale3*boxVecZ.y;
    delta.z -= scale3*boxVecZ.z;
    real scale2 = floor(delta.y*invBoxSize.y+(real) 0.5);
    delta.x -= scale2*boxVecY.x;
    delta.y -= scale2*boxVecY.y;
    real scale1 = floor(delta.x*invBoxSize.x+(real) 0.5);
    delta.x -= scale1*boxVecX.x;
#endif
    return delta;
}

/**
 * Compute the electron density of every particle, and the embedding energy.
 */
KERNEL void computeEAMDensity(int numAtoms, GLOBAL const real4* RESTRICT posq, GLOBAL const int* RESTRICT atomIndex,
        GLOBAL const int* RESTRICT flags, GLOBAL const real* RESTRICT params, GLOBAL real* RESTRICT rho,
        GLOBAL real* RESTRICT dFdrho, GLOBAL mixed* RESTRICT energyBuffer,
        real4 boxSize, real4 invBoxSize, real4 boxVecX, real4 boxVecY, real4 boxVecZ) {
    LOCAL real4 tilePos[THREAD_BLOCK_SIZE];
    LOCAL int tileValid[THREAD_BLOCK_SIZE];
    int i = GLOBAL_ID;
    bool active = (i < numAtoms && flags[atomIndex[i]] != 0);
    real4 pos = (active ? posq[i] : make_real4(0, 0, 0, 0));
    real d = PARAM_D, cutoff2 = PARAM_CUTOFF*PARAM_CUTOFF;
    real density = 0;
    for (int base = 0; base < numAtoms; base += THREAD_BLOCK_SIZE) {
        int j = base+LOCAL_ID;
        bool valid = (j < numAtoms && flags[atomIndex[j]] != 0);
        tilePos[LOCAL_ID] = (valid ? posq[j] : make_real4(0, 0, 0, 0));
        tileValid[LOCAL_ID] = valid;
        SYNC_THREADS;
        if (active) {
            for (int k = 0; k < THREAD_BLOCK_SIZE; k++) {
                if (tileValid[k] && base+k != i) {
                    real3 delta = eamDelta(pos, tilePos[k], boxSize, invBoxSize, boxVecX, boxVecY, boxVecZ);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    if (r2 < cutoff2) {
                        real r = SQRT(r2);
                        if (r < d) {
                            real dr = r-d;
                            real dr2 = dr*dr;
                            density += PARAM_A2*dr2*(1+PARAM_B2*dr2);
                        }
                    }
                }
            }
        }
        SYNC_THREADS;
    }
    if (i < numAtoms) {
        rho[i] = density;
        real deriv = 0;
        if (active && density > 0) {
            real root = SQRT(density);
            energyBuffer[GLOBAL_ID] -= root;
            deriv = -0.5f/root;
        }
        dFdrho[i] = deriv;
    }
}

/**
 * Compute the pair potential energy and the forces.  Each pair is visited from both ends, so every
 * thread only writes the force on its own particle.
 */
KERNEL void computeEAMForces(int numAtoms, int paddedNumAtoms, GLOBAL const real4* RESTRICT posq, GLOBAL const int* RESTRICT atomIndex,
        GLOBAL const int* RESTRICT flags, GLOBAL const real* RESTRICT params, GLOBAL const real* RESTRICT dFdrho,
        GLOBAL mm_long* RESTRICT forceBuffers, GLOBAL mixed* RESTRICT energyBuffer,
        real4 boxSize, real4 invBoxSize, real4 boxVecX, real4 boxVecY, real4 boxVecZ) {
    LOCAL real4 tilePos[THREAD_BLOCK_SIZE];
    LOCAL real tileDeriv[THREAD_BLOCK_SIZE];
    LOCAL int tileValid[THREAD_BLOCK_SIZE];
    int i = GLOBAL_ID;
    bool active = (i < numAtoms && flags[atomIndex[i]] != 0);
    real4 pos = (active ? posq[i] : make_real4(0, 0, 0, 0));
    real myDeriv = (active ? dFdrho[i] : 0);
    real d = PARAM_D, c = PARAM_C, cutoff2 = PARAM_CUTOFF*PARAM_CUTOFF;
    real c0 = params[3], c1 = params[4], c2 = params[5], c3 = params[6], c4 = params[7];
    real3 force = make_real3(0, 0, 0);
    mixed energy = 0;
    for (int base = 0; base < numAtoms; base += THREAD_BLOCK_SIZE) {
        int j = base+LOCAL_ID;
        bool valid = (j < numAtoms && flags[atomIndex[j]] != 0);
        tilePos[LOCAL_ID] = (valid ? posq[j] : make_real4(0, 0, 0, 0));
        tileDeriv[LOCAL_ID] = (valid ? dFdrho[j] : 0);
        tileValid[LOCAL_ID] = valid;
        SYNC_THREADS;
        if (active) {
            for (int k = 0; k < THREAD_BLOCK_SIZE; k++) {
                if (tileValid[k] && base+k != i) {
                    real3 delta = eamDelta(pos, tilePos[k], boxSize, invBoxSize, boxVecX, boxVecY, boxVecZ);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    if (r2 < cutoff2) {
                        real r = SQRT(r2);
                        real dEdr = 0;
                        if (r < c) {
                            real dr = r-c;
                            real poly = c0+r*(c1+r*(c2+r*(c3+r*c4)));
                            real dpoly = c1+r*(2*c2+r*(3*c3+r*4*c4));
                            energy += 0.5f*dr*dr*poly;
                            dEdr += dr*(2*poly+dr*dpoly);
                        }
                        if (r < d) {
                            real dr = r-d;
                            real dphi = PARAM_A2*dr*(2+4*PARAM_B2*dr*dr);
                            dEdr += (myDeriv+tileDeriv[k])*dphi;
                        }
                        real scale = dEdr/r;
                        force.x += delta.x*scale;
                        force.y += delta.y*scale;
                        force.z += delta.z*scale;
                    }
                }
            }
        }
        SYNC_THREADS;
    }
    if (active) {
        forceBuffers[i] += realToFixedPoint(force.x);
        forceBuffers[i+paddedNumAtoms] += realToFixedPoint(force.y);
        forceBuffers[i+2*paddedNumAtoms] += realToFixedPoint(force.z);
        energyBuffer[GLOBAL_ID] += energy;
    }
}
