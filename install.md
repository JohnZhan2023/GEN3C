conda create -n pw python=3.10
cd segment_anything
pip install -e .

conda install -c conda-forge colmap==3.11.1

pip install opencv-python==4.11.0.86

pip install torchvision==0.22.1
pip install torch==2.7.1
pip install -e . --no-build-isolation
pip install imageio
pip install nerfview
pip install matplotlib
pip install splines
pip install tyro
pip install git+https://github.com/rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e
pip install numpy==1.24.4
pip install tensorboard
pip install torchmetrics
pip install scikit-learn
pip install open3d==0.19.0

cd submodules/depth_diff_gaussian_rasterization_min
pip install -e . --no-build-isolation
cd ..
cd diff-gaussian-rasterization-main
pip install -e . --no-build-isolation

pip install flask_socketio
pip install flask_cors


cd pytorch3d
pip install -e . --no-build-isolation
pip install plyfile
pip install git+https://github.com/shuyueW1991/simple_knn_illustration.git

cd submodules/simple_knn_illustration
pip install . --no-build-isolation

pip install kornia
pip install diffusers==0.36.0

pip install rp
pip install einops
pip install icecream
pip install transformers==4.57.3
<!-- pip install accelerate -->
pip install sentencepiece protobuf
pip install peft

pip install git+https://github.com/rahul-goel/fused-ssim/ --no-build-isolation