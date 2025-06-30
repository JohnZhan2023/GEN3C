cd submodules/GEN3C

CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python cosmos_predict1/diffusion/inference/gen3c_single_image.py \
    --checkpoint_dir /viscam/projects/neural_wind_tunnel/checkpoints_new \
    --input_image_path ../../examples/imgs/venice/venice.png \
    --video_save_name test_single_image \
    --guidance 1 \
    --foreground_masking \
    --trajectory clockwise \
    --offload_diffusion_transformer \
    --offload_tokenizer \
    --offload_text_encoder_model \
    --offload_prompt_upsampler \
    --offload_guardrail_models \
    --disable_guardrail \
    --disable_prompt_encoder