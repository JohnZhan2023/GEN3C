## Preparation for Running
```bash
# source /viscam/u/koven/switch-cuda.sh 11.8
# l40s
mamba create -n wonderplay2 python=3.10
cd stable-virtual-camera
pip install -e .
cd ..
pip install gsplat
cd segment_anything
conda install -c conda-forge colmap
pip install matplotlib
pip install git+https://github.com/rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e
pip install nerfview
pip install tensorboard
pip install torchmetrics
pip install scikit-learn
cd Genesis
pip install -e ".[dev]"


# 克隆 PyTorch3D 仓库
git clone https://github.com/facebookresearch/pytorch3d.git
cd pytorch3d
# 安装
pip install -e .
```


For simulation part, you should activate the env:
```bash
conda activate /svl/u/zzli/conda/envs/wpenv
```
For the img-to-3D, you can use the env:
```bash
conda activate wonderplay2
```

For SDS optimization, the env is threestudio:
```bash
conda activate threestudio
```


## Pipeline
### Lift 2D images to 3D scene which can be viewed 360 degree
1. use stable-virtual-camera to generate orbit-trajectory video
2. optimize the gaussian representation maybe with the static SDS loss
### Simulation
1. As the genesis simulation(Genesis/genesis) is based on the point clouds, we should sample the cloud point from the 2d GS, so a gs2pt function is needed. The sampling should be dense and even.
2. Secondly, using the extract cloud points, we input it into the genesis's scence using add_obj. I stronly recommend you to follow the structure of oriented_pbd/diff_simulator_v3.py to form a simulator. I can input the gs into the simulator and the simulator can be simulated via genesis. 
3. Finally, we should render from the simulated cloud point.

1. Given the 2dgs-version of the scene(3d_result/jam_seg_2dgs/final_ckpt.pt), you can find the discrimitive flag in the file ```merge_models.py```. Then I want you to fit the 2dgs into the pipeline of the ```run_genesis.py```. Discard the slicing model like depth anything. Directly turn the 2dgs into mesh(I think the process can be found in ```oriented_pbd/diff_simulator_v3.py```). Then you can use the genesis to simulate the whole process and render the result. Leave the force function for me.

> tips: you are allowed to create two files:  run_wonderplay_simulation.py and oriented_pbd/diff_simulator_v4.py. In run_wonderplay_simulation.py, you write the pipeline and in oriented_pbd/diff_simulator_v4.py, you create the class to change the gs to pt. 
### Use video model to optimize the 4D gaussian via dynamic SDS loss