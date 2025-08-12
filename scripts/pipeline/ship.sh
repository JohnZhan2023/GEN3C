CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/ship.yaml


python submodules/vggt/demo_colmap.py --config_path examples/configs/ship.yaml
scripts/img-to-3D/colmap.sh 3d_result/ship/images 3d_result/ship
python colmap.py  3d_result/ship/ship_spin_left_images 3d_result/ship/ship_spin_right_images  3d_result/ship


python seg_video.py --config_path examples/configs/ship.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/ship/ship.mp4 --outdir 3d_result/ship/3d


python simple_trainer_2dgs_seg.py --config examples/configs/ship.yaml
python segment_gaussians.py --config_path examples/configs/ship.yaml



conda activate /svl/u/zzli/conda/envs/wpenv
python simulation.py --config examples/configs/ship.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/ship.yaml

python render_particle_dynamics.py --config examples/configs/ship.yaml

python run_video_model_v2.py --config examples/configs/ship.yaml

python run_optim_4d_v2.py --config examples/configs/ship.yaml