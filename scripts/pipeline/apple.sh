CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/apple.yaml --save_buffer


python submodules/vggt/demo_colmap.py --config_path examples/configs/apple.yaml
scripts/img-to-3D/colmap.sh 3d_result/apple/images 3d_result/apple
python colmap.py  3d_result/apple/apple_spin_left_images 3d_result/apple/apple_spin_right_images  3d_result/apple


python seg_video.py --config_path examples/configs/apple.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/apple/apple.mp4 --outdir 3d_result/apple/3d


python simple_trainer_2dgs_seg.py --config examples/configs/apple.yaml
python segment_gaussians.py --config_path examples/configs/apple.yaml



conda activate /svl/u/zzli/conda/envs/wpenv
python simulation.py --config examples/configs/apple.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/apple.yaml

python render_particle_dynamics.py --config examples/configs/apple.yaml

python run_video_model_v2.py --config examples/configs/apple.yaml

python run_optim_4d_v2.py --config examples/configs/apple.yaml