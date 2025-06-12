cd gsplat
cd examples
CUDA_VISIBLE_DEVICES=0 python simple_viewer_2dgs.py \
    --ckpt ../../3d_result/jam_seg_2dgs/final_ckpt.pt \
    --port 8080