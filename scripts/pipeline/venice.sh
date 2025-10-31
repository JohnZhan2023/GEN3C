conda activate cosmos-predict1
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py --config_path ../../examples/configs/venice.yaml


python colmap.py  3d_result/venice/venice_spin_left_images 3d_result/venice/venice_spin_right_images  3d_result/venice


python seg_video.py --config_path examples/configs/venice.yaml
# python submodules/Depth-Anything/run_video.py --encoder vitl --video-path 3d_result/snow_man/snow_man.mp4 --outdir 3d_result/snow_man/3d


python simple_trainer_2dgs_seg.py --config examples/configs/venice.yaml
python segment_gaussians.py --config_path examples/configs/venice.yaml



conda activate genesis
python simulation.py --config examples/configs/venice.yaml

python simple_trainer_3dgs_dev.py --config examples/configs/venice.yaml

conda activate /svl/u/zzli/conda/envs/wpenv
python render_particle_dynamics.py --config examples/configs/venice.yaml

python run_video_model_v2.py --config examples/configs/venice.yaml

python run_optim_4d_v2.py --config examples/configs/venice.yaml

python generate.py --task ti2v-5B --size 1280*704 --ckpt_dir ./Wan2.2-TI2V-5B --offload_model True --convert_model_dtype --t5_cpu --prompt "In a Venetian canal, a boat moves forward, generating ripples across the water. The background buildings remain static. The camera executes a semicircular trajectory around the scene's center, initially moving left, then right."

CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_baseline.py --config_path ../../examples/configs/venice.yaml


python /viscam/projects/neural_wind_tunnel/Wonderplay2/baseline_wan.py \
  --prompt "In a Venetian canal, a boat moves forward, generating ripples across the water. The camera moving left." \
  --image examples/imgs/venice/venice.png \
  --image-size 1280x704 \
  --output-dir 3d_result/venice/wan_baseline
