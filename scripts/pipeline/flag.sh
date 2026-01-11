CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python gen3c_single_image.py --config_path examples/configs/flag.yaml --checkpoint_dir /viscam/projects/neural_wind_tunnel/checkpoints_new --save_buffer



python colmap.py  3d_result/flag/stage1_reconstruction/flag_spin_left_images 3d_result/flag/stage1_reconstruction/flag_spin_right_images  3d_result/flag/stage1_reconstruction


python seg_video.py --config_path examples/configs/flag.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/apple/apple.mp4 --outdir 3d_result/apple/3d


python simple_trainer_2dgs_seg.py --config examples/configs/flag.yaml


python segment_gaussians.py --config_path examples/configs/flag.yaml

conda activate genesis
unset LD_LIBRARY_PATH
python simulation.py --config examples/configs/flag.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/flag.yaml 

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/flag.yaml

python run_video_model_v2.py --config examples/configs/flag.yaml

python run_optim_4d_v2.py --config examples/configs/flag.yaml  --round_num 1
python run_optim_4d_v2.py --config examples/configs/flag.yaml --round_num 2 --semi_round True
python run_optim_4d_v2.py --config examples/configs/flag.yaml  --round_num 3

65 65

python sdedit_optimize.py --input_video 3d_result/flag/render_complete_scene/complete_scene.mp4 \
    --output_dir 3d_result/flag/demo \
    --prompt "A triangular opaque blue flag is blown down by wind and flattened, background static." \
    --prev_segment_sdedit_strength 0.65 \
    --sdedit_strength 0.6 \
    --segments 3

python merge_videos.py --video1 3d_result/flag/demo/segment_1/sdedit_0.450.mp4 --video2 3d_result/flag/demo/segment_2/sdedit_0.500.mp4 --video3 3d_result/flag/demo/segment_3/sdedit_0.600.mp4 --output 3d_result/flag/demo/final_merged_video.mp4
# --prompt "A clay is pushed to the left, background static." \