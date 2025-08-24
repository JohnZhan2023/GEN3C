CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/smoke.yaml


python submodules/vggt/demo_colmap.py --config_path examples/configs/smoke.yaml
scripts/img-to-3D/colmap.sh 3d_result/smoke/images 3d_result/smoke
python colmap.py  3d_result/smoke/smoke_spin_left_images 3d_result/smoke/smoke_spin_right_images  3d_result/smoke


python seg_video.py --config_path examples/configs/smoke.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/smoke/smoke.mp4 --outdir 3d_result/smoke/3d


python simple_trainer_2dgs_seg.py --config examples/configs/smoke.yaml
python segment_gaussians.py --config_path examples/configs/smoke.yaml



conda activate /svl/u/zzli/conda/envs/wpenv
python simulation.py --config examples/configs/smoke.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/smoke.yaml

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/smoke.yaml

python run_video_model_v2.py --config examples/configs/smoke.yaml

python run_optim_4d_v2.py --config examples/configs/smoke.yaml