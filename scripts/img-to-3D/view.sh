CUDA_VISIBLE_DEVICES=0 python gsplat/examples/simple_viewer_2dgs.py \
    --ckpt   3d_result/castle/3d/ckpts/ckpt_9999_rank0.pt \
    --port 8080


CUDA_VISIBLE_DEVICES=0 python gsplat/examples/simple_viewer.py \
    --ckpt 3d_result/venice/foreground/foreground.pt  \
    --port 8080