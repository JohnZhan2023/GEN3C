# cd stable-virtual-camera
# python demo.py \
#     --data_path ../examples/imgs/boat \
#     --task img2trajvid_s-prob \
#     --traj_prior orbit \
#     --num_targets 49 \
#     --L_short 576 \
#     --use_traj_prior True \
#     --chunk_strategy interp
# python demo.py \
#     --data_path ../examples/imgs/boat2 \
#     --task img2trajvid_s-prob \
#     --traj_prior lemniscate \
#     --num_targets 49 \
#     --L_short 576 \
#     --use_traj_prior True \
#     --chunk_strategy interp

python stable-virtual-camera/demo.py --config_path examples/configs/jam.yaml