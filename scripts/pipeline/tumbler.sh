conda activate cosmos-predict1
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/tumbler.yaml --prompt "A Totoro tumbler toy in the foreground of a room filled with various collectible toys and figurines, including a Harry Potter poster, under soft window lighting."



python colmap.py  3d_result/tumbler/tumbler_spin_left_images 3d_result/tumbler/tumbler_spin_right_images  3d_result/tumbler


python seg_video.py --config_path examples/configs/tumbler.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/apple/apple.mp4 --outdir 3d_result/apple/3d


python simple_trainer_2dgs_seg.py --config examples/configs/tumbler.yaml


python segment_gaussians.py --config_path examples/configs/tumbler.yaml

python demo.py --image_path ../../3d_result/tumbler/segment.png

conda activate genesis
python simulation.py --config examples/configs/tumbler.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/tumbler.yaml 

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/tumbler.yaml

python run_video_model_v2.py --config examples/configs/tumbler.yaml

python run_optim_4d_v2.py --config examples/configs/tumbler.yaml --round_num 1 --semi_round True 