## Preparation for Running
```bash
source /viscam/u/koven/switch-cuda.sh 11.8
```

## Pipeline
### Lift 2D images to 3D scene which can be viewed 360 degree
1. use stable-virtual-camera to generate orbit-trajectory video
2. optimize the gaussian representation maybe with the static SDS loss
### Simulation
### Use video model to optimize the 4D gaussian via dynamic SDS loss