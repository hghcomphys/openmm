# EAM Force Benchmark


## Linear scaling

This benchmark checks how the run time of the EAM force scales with the number of atoms.
It runs the `HelloMetal` example. 

### Running

Build OpenMM with the EAM plugin and the examples, so that `HelloMetal` exists
(`HelloMetal` in this folder is a symlink to `../HelloMetal`). Then run:

```bash
pixi run python benchmark_eam_scaling.py --min-cells 6 --max-cells 16 --steps 1000 --platforms CUDA --plot eam_scaling.png
```
The number of atoms is `4 * cells^3` for Cu, so 6 to 16 cells is 864 to 16384 atoms.

The script prints a table (time, ms/step, µs/step/atom) and a linear fit for each platform,
then saves the plot.

### Result

Measured time for 1000 steps against the number of atoms, with a linear fit:

![EAM force linear scaling](eam_scaling.png)

