conda activate cosmos-predict1
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/cake.yaml 



python colmap.py  3d_result/cake/cake_spin_left_images 3d_result/cake/cake_spin_right_images  3d_result/cake


python seg_video.py --config_path examples/configs/cake.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/apple/apple.mp4 --outdir 3d_result/apple/3d


python simple_trainer_2dgs_seg.py --config examples/configs/cake.yaml


python segment_gaussians.py --config_path examples/configs/cake.yaml

python demo.py --image_path ../../3d_result/cake/segment.png

conda activate genesis
unset LD_LIBRARY_PATH
python simulation.py --config examples/configs/cake.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/cake.yaml 

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/cake.yaml

python run_video_model_v2.py --config examples/configs/cake.yaml

python run_optim_4d_v2.py --config examples/configs/cake.yaml --semi_round True --round_num 1
python run_optim_4d_v2.py --config examples/configs/cake.yaml --semi_round True --round_num 2
python run_optim_4d_v2.py --config examples/configs/cake.yaml --semi_round True --round_num 3