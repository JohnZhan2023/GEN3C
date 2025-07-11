python stable-virtual-camera/demo.py --config_path examples/configs/venice.yaml
python submodules/vggt/demo_colmap.py --config_path examples/configs/venice.yaml
python seg_video.py --config_path examples/configs/venice.yaml
python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/venice/test_single_image.mp4 --outdir 3d_result/venice/3d

CUDA_VISIBLE_DEVICES=0 python gsplat/examples/simple_trainer_2dgs.py --config examples/configs/venice.yaml
python segment_gaussians.py --config_path examples/configs/venice.yaml
python simulation.py --config examples/configs/venice.yaml
python run_video_model_v2.py --config examples/configs/venice.yaml
python run_optim_4d_v2.py --config examples/configs/venice.yaml