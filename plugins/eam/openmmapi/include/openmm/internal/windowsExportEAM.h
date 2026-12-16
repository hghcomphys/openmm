#ifndef OPENMM_WINDOWSEXPORTEAM_H_
#define OPENMM_WINDOWSEXPORTEAM_H_

/*
 * See windowsExportDrude.h for an explanation of the dllexport/dllimport logic.
 * The library defines OPENMM_EAM_BUILDING_{SHARED|STATIC}_LIBRARY while it is built.
 */

#ifdef _MSC_VER
    // We don't want to hear about how sprintf is "unsafe".
    #pragma warning(disable:4996)
    // Keep MS VC++ quiet about lack of dll export of private members.
    #pragma warning(disable:4251)
    #if defined(OPENMM_EAM_BUILDING_SHARED_LIBRARY)
        #define OPENMM_EXPORT_EAM __declspec(dllexport)
    #elif defined(OPENMM_EAM_BUILDING_STATIC_LIBRARY) || defined(OPENMM_EAM_USE_STATIC_LIBRARIES)
        #define OPENMM_EXPORT_EAM
    #else
        #define OPENMM_EXPORT_EAM __declspec(dllimport)   // i.e., a client of a shared library
    #endif
#else
    #define OPENMM_EXPORT_EAM // Linux, Mac
#endif

#endif // OPENMM_WINDOWSEXPORTEAM_H_
