CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python gen3c_single_image.py --config_path examples/configs/clay.yaml --checkpoint_dir /viscam/projects/neural_wind_tunnel/checkpoints_new --save_buffer



python colmap.py  3d_result/clay/stage1_reconstruction/clay_spin_left_images 3d_result/clay/stage1_reconstruction/clay_spin_right_images  3d_result/clay/stage1_reconstruction


python seg_video.py --config_path examples/configs/clay.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/apple/apple.mp4 --outdir 3d_result/apple/3d


python simple_trainer_2dgs_seg.py --config examples/configs/clay.yaml


python segment_gaussians.py --config_path examples/configs/clay.yaml

python demo.py --image_path /viscam/projects/neural_wind_tunnel/Wonderplay2/examples/imgs/clay/clay.png

conda activate genesis
python simulation.py --config examples/configs/clay.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/clay.yaml 

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/clay.yaml

python run_video_model_v2.py --config examples/configs/clay.yaml

python run_optim_4d_v2.py --config examples/configs/clay.yaml --semi_round True --round_num 1
python run_optim_4d_v2.py --config examples/configs/clay.yaml --round_num 2 --semi_round True
python run_optim_4d_v2.py --config examples/configs/clay.yaml --semi_round True --round_num 3