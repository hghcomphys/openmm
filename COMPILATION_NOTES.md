Clone the repository branch `compilation`:


```bash
pixi install
```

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


```bash
make -j8
make install
```


Update `.bashrc`

```bash
export LD_LIBRARY_PATH="${HOME}/openmm/build/lib:${LD_LIBRARY_PATH}"
export OPENMM_PLUGIN_DIR=${HOME}/openmm/build/lib/plugins
```



Test:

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

