cd stable-virtual-camera
python demo.py \
    --data_path ../examples/imgs/jam-5 \
    --task img2trajvid_s-prob \
    --traj_prior orbit \
    --num_targets 49 \
    --L_short 576 \
    --use_traj_prior True \
    --chunk_strategy interp

cd ../

cd submodules/vggt
python demo_colmap.py --scene_dir ../../3d_result/jam_4/3d
cd ../../

# 1. segment the video
python seg_video.py \
    --video_path stable-virtual-camera/work_dirs/demo/img2trajvid_s-prob/jam_5/samples-rgb.mp4 \
    --output_dir 3d_result/jam_4

cd gsplat
cd examples
# 2. train the gaussian model
CUDA_VISIBLE_DEVICES=0 python simple_trainer_2dgs.py \
    --data_dir ../../3d_result/jam_4/3d \
    --data_factor 1 \
    --result_dir ../../3d_result/jam_4/3d 

cd ../../
# 3. segment the gaussian model
python segment_gaussians.py

