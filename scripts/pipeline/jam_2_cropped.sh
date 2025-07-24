CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/jam_2.yaml

python seg_video.py --config_path examples/configs/jam_2_cropped.yaml
python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/jam_2_cropped/jam_2.mp4 --outdir 3d_result/jam_2_cropped/3d


python simple_trainer_2dgs_seg.py --config examples/configs/jam_2_cropped.yaml
python segment_gaussians.py --config_path examples/configs/jam_2_cropped.yaml

python simple_trainer_2dgs_dev.py --config examples/configs/jam_2_cropped.yaml

conda activate /svl/u/zzli/conda/envs/wpenv
python simulation.py --config examples/configs/jam_2_cropped.yaml

python render_particle_dynamics.py --config examples/configs/jam_2_cropped.yaml

python run_video_model_v2.py --config examples/configs/jam_2_cropped.yaml

python run_optim_4d_v2.py --config examples/configs/jam_2_cropped.yaml