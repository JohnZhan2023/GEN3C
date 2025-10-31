conda activate cosmos-predict1
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/tea_pot.yaml 



python colmap.py  3d_result/tea_pot/tea_pot_spin_left_images 3d_result/tea_pot/tea_pot_spin_right_images  3d_result/tea_pot


python seg_video.py --config_path examples/configs/tea_pot.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/apple/apple.mp4 --outdir 3d_result/apple/3d


python simple_trainer_2dgs_seg.py --config examples/configs/tea_pot.yaml


python segment_gaussians.py --config_path examples/configs/tea_pot.yaml

python demo.py --image_path 3d_result/tea_pot/segment.png

conda activate genesis
python simulation.py --config examples/configs/tea_pot.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/tea_pot.yaml 

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/tea_pot.yaml

python run_video_model_v2.py --config examples/configs/tea_pot.yaml

python run_optim_4d_v2.py --config examples/configs/tea_pot.yaml --semi_round True --round_num 1
python run_optim_4d_v2.py --config examples/configs/tea_pot.yaml --semi_round True --round_num 2
python run_optim_4d_v2.py --config examples/configs/tea_pot.yaml --semi_round True --round_num 3