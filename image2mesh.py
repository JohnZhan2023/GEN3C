from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
import os

pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2')
mesh = pipeline(image='3d_result/apple/segment.png')[0]

# 确保tmp文件夹存在
os.makedirs('tmp', exist_ok=True)
# 保存mesh为obj文件
mesh.export('tmp/mesh.obj')
