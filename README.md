![Title](assets/title.png)

# Long-Horizon Action-Conditioned 4D Scene Generation

## Abstract

We introduce PerpetualWonder, a hybrid generative simulator that enables long-horizon, action-conditioned 4D scene generation from a single image. Current works fail at this task because their physical state is decoupled from their visual representation, which prevents generative refinements to update the underlying physics for subsequent interactions. PerpetualWonder solves this by introducing the first true closed-loop system. It features a novel unified representation that creates a bidirectional link between the physical state and visual primitives, allowing generative refinements to correct both the dynamics and appearance. It also introduces a robust update mechanism that gathers supervision from multiple viewpoints to resolve optimization ambiguity. Experiments demonstrate that from a single image, PerpetualWonder can successfully simulate complex, multi-step interactions from long-horizon actions, maintaining physical plausibility and visual consistency.


## Getting Started

For the installation to be done correctly, please proceed only with CUDA-compatible GPU available. It requires 80GB GPU memory to run.

**Tested Environment:**
- PyTorch: 2.7.1+cu126
- CUDA: 12.6

### Installation

1. Create a conda environment:

```bash
conda create -n pw python=3.10
conda activate pw
```

2. Install Segment Anything:

```bash
cd segment_anything
pip install -e .
cd ..
```

3. Install COLMAP:

```bash
conda install -c conda-forge colmap==3.11.1
```

4. Install Python dependencies:

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

5. Install submodules:

```bash
cd submodules/depth_diff_gaussian_rasterization_min
pip install -e . --no-build-isolation
cd ../diff-gaussian-rasterization-main
pip install -e . --no-build-isolation
cd ../..
```

6. Install PyTorch3D and simple_knn_illustration:

```bash
cd pytorch3d
pip install -e . --no-build-isolation
cd ..
pip install git+https://github.com/shuyueW1991/simple_knn_illustration.git
cd submodules/simple_knn_illustration
pip install . --no-build-isolation
cd ../..
```

### Run examples


### How to add more examples?

