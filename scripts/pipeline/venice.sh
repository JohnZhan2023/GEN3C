CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/venice.yaml


python colmap.py  3d_result/venice/venice_spin_left_images 3d_result/venice/venice_spin_right_images  3d_result/venice


python seg_video.py --config_path examples/configs/venice.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/snow_man/snow_man.mp4 --outdir 3d_result/snow_man/3d


python simple_trainer_2dgs_seg.py --config examples/configs/venice.yaml
python segment_gaussians.py --config_path examples/configs/venice.yaml



conda activate genesis
python simulation.py --config examples/configs/venice.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/venice.yaml

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/venice.yaml

python run_video_model_v2.py --config examples/configs/venice.yaml

python run_optim_4d_v2.py --config examples/configs/venice.yaml