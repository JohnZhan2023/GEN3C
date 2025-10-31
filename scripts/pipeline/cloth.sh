CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/cloth.yaml


python colmap.py  3d_result/cloth/cloth_spin_left_images 3d_result/cloth/cloth_spin_right_images  3d_result/cloth


python seg_video.py --config_path examples/configs/cloth.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/cloth/cloth.mp4 --outdir 3d_result/cloth/3d


python simple_trainer_2dgs_seg.py --config examples/configs/cloth.yaml
python segment_gaussians.py --config_path examples/configs/cloth.yaml


unset LD_LIBRARY_PATH
conda activate genesis
python simulation.py --config examples/configs/cloth.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/cloth.yaml

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/cloth.yaml

python run_video_model_v2.py --config examples/configs/cloth.yaml

python run_optim_4d_v2.py --config examples/configs/cloth.yaml

CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_baseline.py --config_path ../../examples/configs/cloth.yaml
