CUDA_VISIBLE_DEVICES=0 python gsplat/examples/simple_viewer_2dgs.py \
    --ckpt   3d_result/dumpling/3d/ckpts/ckpt_9999.pt \
    --port 8081


CUDA_VISIBLE_DEVICES=0 python gsplat/examples/simple_viewer.py \
    --ckpt 3d_result/clay/stage1_reconstruction/3d/ckpts/ckpt_9999.pt  \
    --port 8080