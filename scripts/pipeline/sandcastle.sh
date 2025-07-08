python stable-virtual-camera/demo.py --config_path examples/configs/sandcastle.yaml
python submodules/vggt/demo_colmap.py --config_path examples/configs/sandcastle.yaml
python seg_video.py --config_path examples/configs/sandcastle.yaml
CUDA_VISIBLE_DEVICES=0 python gsplat/examples/simple_trainer_2dgs.py --config examples/configs/sandcastle.yaml
python segment_gaussians.py --config_path examples/configs/sandcastle.yaml
python simulation.py --config examples/configs/sandcastle.yaml
python run_video_model_v2.py --config examples/configs/sandcastle.yaml
python run_optim_4d_v2.py --config examples/configs/sandcastle.yaml