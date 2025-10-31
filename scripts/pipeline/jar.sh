CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/jar.yaml


python colmap.py  3d_result/jar/jar_spin_left_images 3d_result/jar/jar_spin_right_images  3d_result/jar


python seg_video.py --config_path examples/configs/jar.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/jar/jar.mp4 --outdir 3d_result/jar/3d


python simple_trainer_2dgs_seg.py --config examples/configs/jar.yaml
python segment_gaussians.py --config_path examples/configs/jar.yaml



conda activate genesis
python simulation.py --config examples/configs/jar.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/jar.yaml

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/jar.yaml

python run_video_model_v2.py --config examples/configs/jar.yaml

python run_optim_4d_v2.py --config examples/configs/jar.yaml

CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_baseline.py --config_path ../../examples/configs/jar.yaml


python /viscam/projects/neural_wind_tunnel/Wonderplay2/baseline_wan.py \
  --prompt "Jam drips from a tilted jam jar onto toast. The camera moving right." \
  --image examples/imgs/jar/jar.png \
  --image-size 1280x704 \
  --output-dir 3d_result/jar/wan_baseline
