conda activate cosmos-predict1
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/castle.yaml  --seed 1



python colmap.py  3d_result/castle/castle_spin_left_images 3d_result/castle/castle_spin_right_images  3d_result/castle


python seg_video.py --config_path examples/configs/castle.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/apple/apple.mp4 --outdir 3d_result/apple/3d


python simple_trainer_2dgs_seg.py --config examples/configs/castle.yaml


python segment_gaussians.py --config_path examples/configs/castle.yaml

python demo.py --image_path ../../3d_result/castle/segment.png

conda activate genesis
python simulation.py --config examples/configs/castle.yaml --round_num 4

python simple_trainer_3dgs_dev.py --config examples/configs/castle.yaml 

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/castle.yaml --round_num 4

python run_video_model_v2.py --config examples/configs/castle.yaml

python run_optim_4d_v2.py --config examples/configs/castle.yaml --round_num 4 --semi_round True