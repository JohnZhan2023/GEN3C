cd submodules/GEN3C
# CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py \
#     --checkpoint_dir /viscam/projects/neural_wind_tunnel/checkpoints_new \
#     --input_image_path ../../examples/imgs/boat2/boat2.png \
#     --video_save_name test_single_image_boat_360_manmade_2 \
#     --guidance 1 \
#     --foreground_masking \
#     --trajectory clockwise \
#     --offload_diffusion_transformer \
#     --offload_tokenizer \
#     --offload_text_encoder_model \
#     --offload_prompt_upsampler \
#     --offload_guardrail_models \
#     --disable_guardrail \
#     --disable_prompt_encoder 


# CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py \
#     --checkpoint_dir /viscam/projects/neural_wind_tunnel/checkpoints_new \
#     --input_image_path ../../examples/imgs/venice/venice.png \
#     --video_save_name test_single_image_venice_360_2 \
#     --guidance 1 \
#     --foreground_masking \
#     --trajectory clockwise \
#     --offload_diffusion_transformer \
#     --offload_tokenizer \
#     --offload_text_encoder_model \
#     --offload_prompt_upsampler \
#     --offload_guardrail_models \
#     --disable_guardrail \
#     --disable_prompt_encoder

# CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py \
#     --checkpoint_dir /viscam/projects/neural_wind_tunnel/checkpoints_new \
#     --input_image_path ../../examples/imgs/Monet_venice/Monet_venice.png \
#     --video_save_name Monet_360_3 \
#     --guidance 1 \
#     --foreground_masking \
#     --trajectory clockwise \
#     --offload_diffusion_transformer \
#     --offload_tokenizer \
#     --offload_text_encoder_model \
#     --offload_prompt_upsampler \
#     --offload_guardrail_models \
#     --disable_guardrail \
#     --disable_prompt_encoder

CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py \
    --checkpoint_dir /viscam/projects/neural_wind_tunnel/checkpoints_new \
    --input_image_path ../../examples/imgs/jam/jam.jpg \
    --video_save_name Jam_360_0 \
    --guidance 1 \
    --foreground_masking \
    --trajectory "360" \
    --offload_diffusion_transformer \
    --offload_tokenizer \
    --offload_text_encoder_model \
    --offload_prompt_upsampler \
    --offload_guardrail_models \
    --disable_guardrail \
    --disable_prompt_encoder