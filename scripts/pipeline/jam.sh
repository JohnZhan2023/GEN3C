python stable-virtual-camera/demo.py --config_path examples/configs/jam.yaml

CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/jam.yaml --save_buffer


python submodules/vggt/demo_colmap.py --config_path examples/configs/jam.yaml
python seg_video.py --config_path examples/configs/jam.yaml
python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/jam/img2trajvid_s-prob/jam/samples-rgb.mp4 --outdir 3d_result/jam/3d

python simple_trainer_2dgs.py --config examples/configs/jam.yaml
python segment_gaussians.py --config_path examples/configs/jam.yaml

python simple_trainer_2dgs_dev.py --config examples/configs/jam.yaml

python simulation.py --config examples/configs/jam.yaml
python run_video_model_v2.py --config examples/configs/jam.yaml

python submodules/ReCamMaster/inference_recammaster.py --cam_type 10 --dataset_path 3d_result/recam_jam

python run_optim_4d_v2.py --config examples/configs/jam.yaml