#---------------------------------------------------
# OpenMM EAM Plugin
#
# Creates the OpenMMEAM library, which defines EAMForce, and
# per-platform plugin libraries that implement it.
#
# Unix:
#   libOpenMMEAM.so
#   plugins/libOpenMMEAMReference.so
#   plugins/libOpenMMEAMCPU.so
#----------------------------------------------------

SET(OPENMM_EAM_LIBRARY_NAME OpenMMEAM)
SET(SHARED_EAM_TARGET ${OPENMM_EAM_LIBRARY_NAME})

FILE(GLOB_RECURSE SOURCE_EAM_FILES ${CMAKE_CURRENT_SOURCE_DIR}/openmmapi/src/*.cpp)
FILE(GLOB_RECURSE API_EAM_ABS_INCLUDE_FILES ${CMAKE_CURRENT_SOURCE_DIR}/openmmapi/include/*.h)

# Make sure we find these locally before looking in OpenMM/include if
# OpenMM was previously installed there.
INCLUDE_DIRECTORIES(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/openmmapi/include)

ADD_LIBRARY(${SHARED_EAM_TARGET} SHARED ${SOURCE_EAM_FILES} ${API_EAM_ABS_INCLUDE_FILES})
SET_TARGET_PROPERTIES(${SHARED_EAM_TARGET} PROPERTIES LINK_FLAGS "${EXTRA_LINK_FLAGS}" COMPILE_FLAGS "${EXTRA_COMPILE_FLAGS} -DOPENMM_EAM_BUILDING_SHARED_LIBRARY")
TARGET_LINK_LIBRARIES(${SHARED_EAM_TARGET} ${SHARED_TARGET})

# Which hardware platforms to build

ADD_SUBDIRECTORY(platforms/reference)

IF(OPENMM_BUILD_CPU_LIB)
    ADD_SUBDIRECTORY(platforms/cpu)
ENDIF(OPENMM_BUILD_CPU_LIB)

IF(OPENMM_BUILD_CUDA_LIB)
    SET(OPENMM_BUILD_EAM_CUDA_LIB ON CACHE BOOL "Build EAM implementation for CUDA")
ELSE(OPENMM_BUILD_CUDA_LIB)
    SET(OPENMM_BUILD_EAM_CUDA_LIB OFF CACHE BOOL "Build EAM implementation for CUDA")
ENDIF(OPENMM_BUILD_CUDA_LIB)
IF(OPENMM_BUILD_EAM_CUDA_LIB)
    ADD_SUBDIRECTORY(platforms/cuda)
ENDIF(OPENMM_BUILD_EAM_CUDA_LIB)

INSTALL_TARGETS(/lib RUNTIME_DIRECTORY /lib ${SHARED_EAM_TARGET})
FILE(GLOB CORE_HEADERS     openmmapi/include/*.h)
FILE(GLOB TOP_HEADERS      openmmapi/include/openmm/*.h)
FILE(GLOB INTERNAL_HEADERS openmmapi/include/openmm/internal/*.h)
INSTALL_FILES(/include                 FILES ${CORE_HEADERS})
INSTALL_FILES(/include/openmm          FILES ${TOP_HEADERS})
INSTALL_FILES(/include/openmm/internal FILES ${INTERNAL_HEADERS})
