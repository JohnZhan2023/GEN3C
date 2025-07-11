conda activate cosmos-predict1
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/rose.yaml --save_buffer
python submodules/vggt/demo_colmap.py --config_path examples/configs/rose.yaml
python seg_video.py --config_path examples/configs/rose.yaml
python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/rose/rose.mp4 --outdir 3d_result/rose/3d

CUDA_VISIBLE_DEVICES=0 python gsplat/examples/simple_trainer_2dgs.py --config examples/configs/rose.yaml
python segment_gaussians.py --config_path examples/configs/rose.yaml
python simulation.py --config examples/configs/rose.yaml
python run_video_model_v2.py --config examples/configs/rose.yaml
python run_optim_4d_v2.py --config examples/configs/rose.yaml