// params = {A^2, B^2, c, c0, c1, c2, c3, c4, d, cutoff}
#define PARAM_A2 params[0]
#define PARAM_B2 params[1]
#define PARAM_C params[2]
#define PARAM_D params[8]
#define PARAM_CUTOFF params[9]

// The neighbor search uses a uniform grid of cells that are at least as wide as the cutoff.  Particles are sorted
// by cell, so each particle only needs to examine the 27 cells surrounding its own.  The grid layout is stored on the
// device: gridInt = {nx, ny, nz, numCells}.  For a non-periodic system gridReal = {origin x/y/z, 1/cell width x/y/z}.
// For a periodic system the grid spans the periodic box, and cells are indexed in fractional coordinates.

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
 * Find the grid cell containing a particle.
 */
inline DEVICE int3 eamCellCoords(real4 pos, int3 n, GLOBAL const real* RESTRICT gridReal, real4 invBoxSize,
        real4 boxVecX, real4 boxVecY, real4 boxVecZ) {
#ifdef USE_PERIODIC
    real sc = pos.z*invBoxSize.z;
    real sb = (pos.y-sc*boxVecZ.y)*invBoxSize.y;
    real sa = (pos.x-sb*boxVecY.x-sc*boxVecZ.x)*invBoxSize.x;
    sa -= floor(sa);
    sb -= floor(sb);
    sc -= floor(sc);
    return make_int3(min((int) (sa*n.x), n.x-1), min((int) (sb*n.y), n.y-1), min((int) (sc*n.z), n.z-1));
#else
    int x = (int) ((pos.x-gridReal[0])*gridReal[3]);
    int y = (int) ((pos.y-gridReal[1])*gridReal[4]);
    int z = (int) ((pos.z-gridReal[2])*gridReal[5]);
    return make_int3(max(0, min(x, n.x-1)), max(0, min(y, n.y-1)), max(0, min(z, n.z-1)));
#endif
}

/**
 * Reduce the number of cells until it does not exceed maxCells.  Cells only get wider, so they stay valid.
 */
inline DEVICE void eamLimitCells(int3& n, int maxCells) {
    while ((long long) n.x*n.y*n.z > maxCells) {
        if (n.x >= n.y && n.x >= n.z)
            n.x = max(1, n.x/2);
        else if (n.y >= n.z)
            n.y = max(1, n.y/2);
        else
            n.z = max(1, n.z/2);
    }
}

/**
 * Determine the size of the grid.  This is launched with a single thread block of GRID_BLOCK_SIZE threads.
 */
KERNEL void buildEAMGrid(int numAtoms, GLOBAL const real4* RESTRICT posq, GLOBAL const int* RESTRICT atomIndex,
        GLOBAL const int* RESTRICT flags, GLOBAL const real* RESTRICT params, GLOBAL int* RESTRICT gridInt,
        GLOBAL real* RESTRICT gridReal, int maxCells,
        real4 boxSize, real4 invBoxSize, real4 boxVecX, real4 boxVecY, real4 boxVecZ) {
    real minCellWidth = PARAM_CUTOFF*(real) 1.001;
    int3 n;
#ifdef USE_PERIODIC
    if (LOCAL_ID == 0) {
        // Distance between opposite faces of the (reduced, lower triangular) periodic cell.
        real volume = boxVecX.x*boxVecY.y*boxVecZ.z;
        real crossBCx = boxVecY.y*boxVecZ.z;
        real crossBCy = -boxVecY.x*boxVecZ.z;
        real crossBCz = boxVecY.x*boxVecZ.y-boxVecY.y*boxVecZ.x;
        real heightA = volume/SQRT(crossBCx*crossBCx + crossBCy*crossBCy + crossBCz*crossBCz);
        real heightB = boxVecY.y*boxVecZ.z/SQRT(boxVecZ.y*boxVecZ.y + boxVecZ.z*boxVecZ.z);
        real heightC = boxVecZ.z;
        n = make_int3(max(1, min(1024, (int) (heightA/minCellWidth))), max(1, min(1024, (int) (heightB/minCellWidth))),
                max(1, min(1024, (int) (heightC/minCellWidth))));
        eamLimitCells(n, maxCells);
        gridInt[0] = n.x;
        gridInt[1] = n.y;
        gridInt[2] = n.z;
        gridInt[3] = n.x*n.y*n.z;
    }
#else
    LOCAL real minX[GRID_BLOCK_SIZE];
    LOCAL real minY[GRID_BLOCK_SIZE];
    LOCAL real minZ[GRID_BLOCK_SIZE];
    LOCAL real maxX[GRID_BLOCK_SIZE];
    LOCAL real maxY[GRID_BLOCK_SIZE];
    LOCAL real maxZ[GRID_BLOCK_SIZE];
    real3 lo = make_real3(1e30, 1e30, 1e30), hi = make_real3(-1e30, -1e30, -1e30);
    for (int i = LOCAL_ID; i < numAtoms; i += GRID_BLOCK_SIZE) {
        if (flags[atomIndex[i]] != 0) {
            real4 p = posq[i];
            lo = make_real3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z));
            hi = make_real3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z));
        }
    }
    minX[LOCAL_ID] = lo.x;
    minY[LOCAL_ID] = lo.y;
    minZ[LOCAL_ID] = lo.z;
    maxX[LOCAL_ID] = hi.x;
    maxY[LOCAL_ID] = hi.y;
    maxZ[LOCAL_ID] = hi.z;
    SYNC_THREADS;
    for (int step = GRID_BLOCK_SIZE/2; step > 0; step /= 2) {
        if (LOCAL_ID < step) {
            minX[LOCAL_ID] = min(minX[LOCAL_ID], minX[LOCAL_ID+step]);
            minY[LOCAL_ID] = min(minY[LOCAL_ID], minY[LOCAL_ID+step]);
            minZ[LOCAL_ID] = min(minZ[LOCAL_ID], minZ[LOCAL_ID+step]);
            maxX[LOCAL_ID] = max(maxX[LOCAL_ID], maxX[LOCAL_ID+step]);
            maxY[LOCAL_ID] = max(maxY[LOCAL_ID], maxY[LOCAL_ID+step]);
            maxZ[LOCAL_ID] = max(maxZ[LOCAL_ID], maxZ[LOCAL_ID+step]);
        }
        SYNC_THREADS;
    }
    if (LOCAL_ID == 0) {
        real3 extent = make_real3(maxX[0]-minX[0], maxY[0]-minY[0], maxZ[0]-minZ[0]);
        n = make_int3(max(1, min(1024, (int) (extent.x/minCellWidth))), max(1, min(1024, (int) (extent.y/minCellWidth))),
                max(1, min(1024, (int) (extent.z/minCellWidth))));
        eamLimitCells(n, maxCells);
        gridInt[0] = n.x;
        gridInt[1] = n.y;
        gridInt[2] = n.z;
        gridInt[3] = n.x*n.y*n.z;
        gridReal[0] = minX[0];
        gridReal[1] = minY[0];
        gridReal[2] = minZ[0];
        gridReal[3] = n.x/(extent.x*(real) 1.00001+(real) 1e-6);
        gridReal[4] = n.y/(extent.y*(real) 1.00001+(real) 1e-6);
        gridReal[5] = n.z/(extent.z*(real) 1.00001+(real) 1e-6);
    }
#endif
}

/**
 * Assign every particle to a cell, and clear the cell ranges.  Particles that are not part of the
 * force get a key that sorts them after all the others.
 */
KERNEL void assignEAMCells(int numAtoms, int maxCells, GLOBAL const real4* RESTRICT posq, GLOBAL const int* RESTRICT atomIndex,
        GLOBAL const int* RESTRICT flags, GLOBAL const int* RESTRICT gridInt, GLOBAL const real* RESTRICT gridReal,
        GLOBAL int2* RESTRICT sortData, GLOBAL int* RESTRICT cellStart, GLOBAL int* RESTRICT cellEnd,
        real4 boxSize, real4 invBoxSize, real4 boxVecX, real4 boxVecY, real4 boxVecZ) {
    int i = GLOBAL_ID;
    if (i <= maxCells) {
        cellStart[i] = 0;
        cellEnd[i] = 0;
    }
    if (i < numAtoms) {
        int3 n = make_int3(gridInt[0], gridInt[1], gridInt[2]);
        int key = gridInt[3];
        if (flags[atomIndex[i]] != 0) {
            int3 c = eamCellCoords(posq[i], n, gridReal, invBoxSize, boxVecX, boxVecY, boxVecZ);
            key = (c.x*n.y+c.y)*n.z+c.z;
        }
        sortData[i] = make_int2(i, key);
    }
}

/**
 * Record where each cell starts and ends in the sorted list, and copy the positions into sorted order.
 */
KERNEL void findEAMCellRanges(int numActive, GLOBAL const real4* RESTRICT posq, GLOBAL const int2* RESTRICT sortData,
        GLOBAL int* RESTRICT cellStart, GLOBAL int* RESTRICT cellEnd, GLOBAL real4* RESTRICT sortedPos,
        GLOBAL int* RESTRICT sortedIndex) {
    int p = GLOBAL_ID;
    if (p >= numActive)
        return;
    int2 value = sortData[p];
    sortedPos[p] = posq[value.x];
    sortedIndex[p] = value.x;
    if (p == 0 || sortData[p-1].y != value.y)
        cellStart[value.y] = p;
    if (p == numActive-1 || sortData[p+1].y != value.y)
        cellEnd[value.y] = p+1;
}

// Range of neighbor cell offsets along one axis.  With fewer than three periodic cells, wrapping would visit
// the same cell more than once, so only visit each distinct cell once.
#ifdef USE_PERIODIC
#define EAM_RANGE(n, lo, hi) int lo = ((n) >= 3 ? -1 : 0), hi = ((n) >= 3 ? 1 : (n)-1)
#define EAM_WRAP(c, o, n) ((((c)+(o))%(n)+(n))%(n))
#define EAM_SKIP(c, n) false
#else
#define EAM_RANGE(n, lo, hi) int lo = -1, hi = 1
#define EAM_WRAP(c, o, n) ((c)+(o))
#define EAM_SKIP(c, n) ((c) < 0 || (c) >= (n))
#endif

/**
 * Compute the electron density of every particle, and the embedding energy.  Particles are indexed by their
 * position in the sorted list.
 */
KERNEL void computeEAMDensity(int numActive, GLOBAL const real4* RESTRICT sortedPos, GLOBAL const int* RESTRICT cellStart,
        GLOBAL const int* RESTRICT cellEnd, GLOBAL const int* RESTRICT gridInt, GLOBAL const real* RESTRICT gridReal,
        GLOBAL const real* RESTRICT params, GLOBAL real* RESTRICT dFdrho, GLOBAL mixed* RESTRICT energyBuffer,
        real4 boxSize, real4 invBoxSize, real4 boxVecX, real4 boxVecY, real4 boxVecZ) {
    int p = GLOBAL_ID;
    if (p >= numActive)
        return;
    int3 n = make_int3(gridInt[0], gridInt[1], gridInt[2]);
    real4 pos = sortedPos[p];
    int3 cell = eamCellCoords(pos, n, gridReal, invBoxSize, boxVecX, boxVecY, boxVecZ);
    real d = PARAM_D, cutoff2 = PARAM_CUTOFF*PARAM_CUTOFF;
    real density = 0;
    EAM_RANGE(n.x, loX, hiX);
    EAM_RANGE(n.y, loY, hiY);
    EAM_RANGE(n.z, loZ, hiZ);
    for (int ox = loX; ox <= hiX; ox++) {
        int cx = EAM_WRAP(cell.x, ox, n.x);
        if (EAM_SKIP(cx, n.x))
            continue;
        for (int oy = loY; oy <= hiY; oy++) {
            int cy = EAM_WRAP(cell.y, oy, n.y);
            if (EAM_SKIP(cy, n.y))
                continue;
            for (int oz = loZ; oz <= hiZ; oz++) {
                int cz = EAM_WRAP(cell.z, oz, n.z);
                if (EAM_SKIP(cz, n.z))
                    continue;
                int index = (cx*n.y+cy)*n.z+cz;
                int end = cellEnd[index];
                for (int q = cellStart[index]; q < end; q++) {
                    if (q == p)
                        continue;
                    real3 delta = eamDelta(pos, sortedPos[q], boxSize, invBoxSize, boxVecX, boxVecY, boxVecZ);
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
    }
    real deriv = 0;
    if (density > 0) {
        real root = SQRT(density);
        energyBuffer[GLOBAL_ID] -= root;
        deriv = -0.5f/root;
    }
    dFdrho[p] = deriv;
}

/**
 * Compute the pair potential energy and the forces.  Each pair is visited from both ends, so every
 * thread only writes the force on its own particle.
 */
KERNEL void computeEAMForces(int numActive, int paddedNumAtoms, GLOBAL const real4* RESTRICT sortedPos,
        GLOBAL const int* RESTRICT sortedIndex, GLOBAL const int* RESTRICT cellStart, GLOBAL const int* RESTRICT cellEnd,
        GLOBAL const int* RESTRICT gridInt, GLOBAL const real* RESTRICT gridReal, GLOBAL const real* RESTRICT params,
        GLOBAL const real* RESTRICT dFdrho, GLOBAL mm_long* RESTRICT forceBuffers, GLOBAL mixed* RESTRICT energyBuffer,
        real4 boxSize, real4 invBoxSize, real4 boxVecX, real4 boxVecY, real4 boxVecZ) {
    int p = GLOBAL_ID;
    if (p >= numActive)
        return;
    int3 n = make_int3(gridInt[0], gridInt[1], gridInt[2]);
    real4 pos = sortedPos[p];
    int3 cell = eamCellCoords(pos, n, gridReal, invBoxSize, boxVecX, boxVecY, boxVecZ);
    real myDeriv = dFdrho[p];
    real d = PARAM_D, c = PARAM_C, cutoff2 = PARAM_CUTOFF*PARAM_CUTOFF;
    real c0 = params[3], c1 = params[4], c2 = params[5], c3 = params[6], c4 = params[7];
    real3 force = make_real3(0, 0, 0);
    mixed energy = 0;
    EAM_RANGE(n.x, loX, hiX);
    EAM_RANGE(n.y, loY, hiY);
    EAM_RANGE(n.z, loZ, hiZ);
    for (int ox = loX; ox <= hiX; ox++) {
        int cx = EAM_WRAP(cell.x, ox, n.x);
        if (EAM_SKIP(cx, n.x))
            continue;
        for (int oy = loY; oy <= hiY; oy++) {
            int cy = EAM_WRAP(cell.y, oy, n.y);
            if (EAM_SKIP(cy, n.y))
                continue;
            for (int oz = loZ; oz <= hiZ; oz++) {
                int cz = EAM_WRAP(cell.z, oz, n.z);
                if (EAM_SKIP(cz, n.z))
                    continue;
                int index = (cx*n.y+cy)*n.z+cz;
                int end = cellEnd[index];
                for (int q = cellStart[index]; q < end; q++) {
                    if (q == p)
                        continue;
                    real3 delta = eamDelta(pos, sortedPos[q], boxSize, invBoxSize, boxVecX, boxVecY, boxVecZ);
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
                            dEdr += (myDeriv+dFdrho[q])*dphi;
                        }
                        real scale = dEdr/r;
                        force.x += delta.x*scale;
                        force.y += delta.y*scale;
                        force.z += delta.z*scale;
                    }
                }
            }
        }
    }
    int i = sortedIndex[p];
    forceBuffers[i] += realToFixedPoint(force.x);
    forceBuffers[i+paddedNumAtoms] += realToFixedPoint(force.y);
    forceBuffers[i+2*paddedNumAtoms] += realToFixedPoint(force.z);
    energyBuffer[GLOBAL_ID] += energy;
}
