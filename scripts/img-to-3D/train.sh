cd gsplat
cd examples
# CUDA_VISIBLE_DEVICES=0 python simple_trainer_2dgs.py \
#     --data_dir ../../3d_result/jam_4/3d \
#     --data_factor 1 \
#     --result_dir ../../3d_result/jam_4/3d 

CUDA_VISIBLE_DEVICES=0 python simple_trainer_2dgs.py \
    --data_dir ../../3d_result/boat2/3d \
    --data_factor 1 \
    --result_dir ../../3d_result/boat2/3d 
# CUDA_VISIBLE_DEVICES=0 python simple_trainer_2dgs.py \
#     --data_dir ../../3d_result/jam/background \
#     --data_factor 1 \
#     --result_dir ../../3d_result/jam/background 

# CUDA_VISIBLE_DEVICES=0 python simple_trainer.py default \
#     --data_dir ../../3d_result/jam_seg/foreground \
#     --data_factor 1 \
#     --result_dir ../../3d_result/jam_seg_3dgs/foreground

# CUDA_VISIBLE_DEVICES=0 python simple_trainer.py default \
#     --data_dir ../../3d_result/jam_seg/background \
#     --data_factor 1 \
#     --result_dir ../../3d_result/jam_seg_3dgs/background

# CUDA_VISIBLE_DEVICES=0 python simple_viewer_2dgs.py \
#     --ckpt ../../3d_result/jam/background/ckpts/background.pt \
#     --port 8080