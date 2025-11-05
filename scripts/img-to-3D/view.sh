CUDA_VISIBLE_DEVICES=0 python gsplat/examples/simple_viewer_2dgs.py \
    --ckpt   3d_result/tea_pot/3d/ckpts/ckpt_9999_scaling08.pt \
    --port 8080


CUDA_VISIBLE_DEVICES=0 python gsplat/examples/simple_viewer.py \
    --ckpt 3d_result/venice/foreground/foreground.pt  \
    --port 8080