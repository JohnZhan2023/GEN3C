CUDA_VISIBLE_DEVICES=0 python gsplat/examples/simple_viewer_2dgs.py \
    --ckpt  3d_result/smoke_3/3d/ckpts/ckpt_9999_rank0.pt  \
    --port 8080


CUDA_VISIBLE_DEVICES=0 python gsplat/examples/simple_viewer.py \
    --ckpt 3d_result/jam_2/tool/tool.pt 3d_result/jam_2/background/background.pt  \
    --port 8080