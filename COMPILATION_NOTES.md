# Compiling OpenMM

Clone the repository from branch `compilation`:

Install and set up the necessary environment using pixi:

```bash
pixi install
pixi shell
```
This will install CUDA toolkit (e.g., nvcc) as well.


Create build directory

```bash
mkdir build
cd build
```

Build reference (serial):

```bash
cmake .. -DCMAKE_INSTALL_PREFIX=$HOME/openmm/build
```


Or, build parallel CPU and GPU:

```bash
cmake .. -DCMAKE_INSTALL_PREFIX=$HOME/openmm/build \
    -DOPENMM_BUILD_CPU_LIB=ON \
    -DOPENMM_BUILD_CUDA_LIB=ON \
    -DCUDA_TOOLKIT_ROOT_DIR=$HOME/openmm/.pixi/envs/default
```

Compile and install OpenMM

```bash
make -j8
make install
```


Update `.bashrc`

```bash
export LD_LIBRARY_PATH="${HOME}/openmm/build/lib:${LD_LIBRARY_PATH}"
export OPENMM_PLUGIN_DIR=${HOME}/openmm/build/lib/plugins
```

Test example:

```C
#include <openmm/Platform.h>
#include <iostream>

int main() {
    for(int i=0;i<OpenMM::Platform::getNumPlatforms();i++)
        std::cout << OpenMM::Platform::getPlatform(i).getName() << std::endl;
}
```

Set manually platform to `CUDA`:

```C
OpenMM::Platform& platform = OpenMM::Platform::getPlatformByName("CUDA");
```

OpenMM automatically set the fasted available platform.


To access OpenMM via Python

```bash
cd python  # inside build directory
pixi run python -m pip install --no-build-isolation -e .
```

This will (pip) install the compiled OpenMM in the environment.
Note: Two environment variables `OPENMM_INCLUDE_PATH` and `OPENMM_LIB_PATH` are required and those are already set in `pixi.toml` file.


Test example: 

```python
python -c "import openmm; print(openmm.__version__)"
```

