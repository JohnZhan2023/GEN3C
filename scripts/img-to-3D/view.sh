cd gsplat
cd examples
CUDA_VISIBLE_DEVICES=0 python simple_viewer_2dgs.py \
    --ckpt ../../3d_result/jam_2/background/background.pt \
    --port 8080