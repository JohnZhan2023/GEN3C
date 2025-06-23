cd gsplat
cd examples
CUDA_VISIBLE_DEVICES=0 python simple_viewer_2dgs.py \
    --ckpt ../../3d_result/jam_4/foreground/foreground.pt \
    --port 8080