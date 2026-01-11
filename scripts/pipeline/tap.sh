CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python gen3c_single_image.py --config_path examples/configs/tap.yaml --checkpoint_dir /viscam/projects/neural_wind_tunnel/checkpoints_new --save_buffer



python colmap.py  3d_result/tap/stage1_reconstruction/tap_spin_left_images 3d_result/tap/stage1_reconstruction/tap_spin_right_images  3d_result/tap/stage1_reconstruction


python seg_video.py --config_path examples/configs/tap.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/apple/apple.mp4 --outdir 3d_result/apple/3d


python simple_trainer_2dgs_seg.py --config examples/configs/tap.yaml


python segment_gaussians.py --config_path examples/configs/tap.yaml

conda activate genesis
python simulation.py --config examples/configs/tap.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/tap.yaml 

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/tap.yaml

python run_video_model_v2.py --config examples/configs/tap.yaml

python run_optim_4d_v2.py --config examples/configs/tap.yaml  --round_num 1
python run_optim_4d_v2.py --config examples/configs/tap.yaml --round_num 2 --semi_round True
python run_optim_4d_v2.py --config examples/configs/tap.yaml --semi_round True --round_num 3

75 

python sdedit_optimize.py --input_video 3d_result/tap/render_complete_scene/complete_scene.mp4 \
    --output_dir 3d_result/tap/demo \
    --prompt "The puddle of water on the table is blown to the right by the wind." \
    --prev_segment_sdedit_strength 0.73 \
    --sdedit_strength 0.85 \
    --segments 3

python merge_videos.py --video1 3d_result/clay/demo/segment_1/sdedit_0.450.mp4 --video2 3d_result/clay/demo/segment_2/sdedit_0.500.mp4 --video3 3d_result/clay/demo/segment_3/sdedit_0.600.mp4 --output 3d_result/clay/demo/final_merged_video.mp4
# --prompt "A clay is pushed to the left, background static." \