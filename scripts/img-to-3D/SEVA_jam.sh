cd stable-virtual-camera
python demo.py \
    --data_path ../examples/imgs/jam-5 \
    --task img2trajvid_s-prob \
    --traj_prior orbit \
    --num_targets 111 \
    --L_short 576 \
    --use_traj_prior True \
    --chunk_strategy interp