conda activate cosmos-predict1
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/block.yaml


python colmap.py  3d_result/block/block_spin_left_images 3d_result/block/block_spin_right_images  3d_result/block

python seg_video.py --config_path examples/configs/block.yaml
python demo.py --image_path ../../3d_result/tumbler/segment.png


python simple_trainer_2dgs_seg.py --config examples/configs/block.yaml
python segment_gaussians.py --config_path examples/configs/block.yaml



conda activate genesis
python simulation.py --config examples/configs/block.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/block.yaml

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/block.yaml

python run_video_model_v2.py --config examples/configs/block.yaml

python run_optim_4d_v2.py --config examples/configs/block.yaml --round_num 1 --semi_round True