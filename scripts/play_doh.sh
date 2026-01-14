conda activate cosmos-predict1
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python PerpetualWonder/reconstruction/gen3c_single_image.py --config_path examples/configs/play_doh.yaml --checkpoint_dir /viscam/projects/neural_wind_tunnel/checkpoints_new --save_buffer



python PerpetualWonder/reconstruction/colmap.py  3d_result/play_doh/stage1_reconstruction/play_doh_spin_left_images 3d_result/play_doh/stage1_reconstruction/play_doh_spin_right_images  3d_result/play_doh/stage1_reconstruction

python PerpetualWonder/reconstruction/seg_video.py --config_path examples/configs/play_doh.yaml

python PerpetualWonder/reconstruction/simple_trainer_2dgs_seg.py --config examples/configs/play_doh.yaml


python PerpetualWonder/reconstruction/segment_gaussians.py --config_path examples/configs/play_doh.yaml

python PerpetualWonder/forwardpass/simulation.py --config examples/configs/play_doh.yaml

python PerpetualWonder/reconstruction/simple_trainer_3dgs_dev.py --config examples/configs/play_doh.yaml 

python PerpetualWonder/forwardpass/render_particle_dynamics.py --config examples/configs/play_doh.yaml


python PerpetualWonder/optimization/run_video_model_v2.py --config examples/configs/play_doh.yaml

python PerpetualWonder/optimization/run_optim_4d_v2.py --config examples/configs/play_doh.yaml  --round_num 1 --semi_round True
python PerpetualWonder/optimization/run_optim_4d_v2.py --config examples/configs/play_doh.yaml --round_num 2 --semi_round True
python PerpetualWonder/optimization/run_optim_4d_v2.py --config examples/configs/play_doh.yaml --round_num 3 --semi_round True
