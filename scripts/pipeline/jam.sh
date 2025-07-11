python stable-virtual-camera/demo.py --config_path examples/configs/jam.yaml
python submodules/vggt/demo_colmap.py --config_path examples/configs/jam.yaml
python seg_video.py --config_path examples/configs/jam.yaml
CUDA_VISIBLE_DEVICES=0 python gsplat/examples/simple_trainer_2dgs.py --config examples/configs/jam.yaml
python segment_gaussians.py --config_path examples/configs/jam.yaml
python simulation.py --config examples/configs/jam.yaml
python run_video_model_v2.py --config examples/configs/jam.yaml

python submodules/ReCamMaster/inference_recammaster.py --cam_type 10 --dataset_path 3d_result/recam_jam

python run_optim_4d_v2.py --config examples/configs/jam.yaml