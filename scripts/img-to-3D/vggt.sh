# cp -r stable-virtual-camera/work_dirs/demo/img2trajvid_s-prob/boat2/samples-rgb 3d_result/boat2/3d
# mv 3d_result/boat2/3d/samples-rgb 3d_result/boat2/3d/images
# cd submodules/vggt

# # python demo_colmap.py --scene_dir ../../3d_result/jam_4/3d
# python demo_colmap.py --scene_dir ../../3d_result/boat2/3d

python submodules/vggt/demo_colmap.py --config_path examples/configs/jam.yaml