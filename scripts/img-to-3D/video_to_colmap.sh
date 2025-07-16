#!/bin/bash

if [ $# -ne 3 ]; then
    echo "用法: $0 <输入视频文件.mp4> <输出文件夹> <帧率(可选，默认1fps)>"
    echo "示例: $0 input.mp4 output 1"
    exit 1
fi

VIDEO_FILE="$1"
OUTPUT_DIR="$2"
FPS="${3:-1}"  # 默认1fps

# 检查输入文件是否存在
if [ ! -f "$VIDEO_FILE" ]; then
    echo "❌ 错误: 视频文件 '$VIDEO_FILE' 不存在"
    exit 1
fi

# 检查ffmpeg是否安装
if ! command -v ffmpeg &> /dev/null; then
    echo "❌ 错误: 需要安装ffmpeg"
    echo "安装命令: sudo apt-get install ffmpeg"
    exit 1
fi

# 检查colmap是否安装
if ! command -v colmap &> /dev/null; then
    echo "❌ 错误: 需要安装COLMAP"
    echo "安装命令: sudo apt-get install colmap"
    exit 1
fi

echo "🎬 开始处理视频: $VIDEO_FILE"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🎯 提取帧率: ${FPS}fps"

# 创建输出目录结构
IMAGES_DIR="${OUTPUT_DIR}/images"
OUTPUT_DIR_3D="${OUTPUT_DIR}/3d"
DATABASE_PATH="${OUTPUT_DIR_3D}/database.db"
SPARSE_DIR="${OUTPUT_DIR_3D}/sparse"
OUTPUT_IMAGES_DIR="${OUTPUT_DIR_3D}/images"

mkdir -p "$IMAGES_DIR" "$OUTPUT_DIR_3D" "$SPARSE_DIR" "$OUTPUT_IMAGES_DIR"

echo "🔄 步骤 1/5: 从视频提取图片序列..."
ffmpeg -i "$VIDEO_FILE" \
    -vf "fps=$FPS" \
    -q:v 2 \
    -frame_pts 1 \
    "$IMAGES_DIR/frame_%04d.jpg" \
    -y

# 检查是否成功提取了图片
FRAME_COUNT=$(ls "$IMAGES_DIR"/*.jpg 2>/dev/null | wc -l)
if [ "$FRAME_COUNT" -eq 0 ]; then
    echo "❌ 错误: 无法从视频中提取图片"
    exit 1
fi

echo "✅ 成功提取了 $FRAME_COUNT 张图片到 $IMAGES_DIR"

echo "📋 步骤 2/5: 复制图片到COLMAP工作目录..."
cp -r "$IMAGES_DIR"/* "$OUTPUT_IMAGES_DIR"/

# 创建factor符号链接
for factor in 2 4 8; do
    ln -sf "images" "${OUTPUT_DIR}/images_${factor}"
done

export QT_QPA_PLATFORM=offscreen

echo "🔧 步骤 3/5: COLMAP特征提取..."
colmap feature_extractor \
    --database_path "$DATABASE_PATH" \
    --image_path "$OUTPUT_IMAGES_DIR" \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model PINHOLE \
    --SiftExtraction.use_gpu 0 \
    --SiftExtraction.max_image_size 2400 \
    --SiftExtraction.max_num_features 8192 \
    --SiftExtraction.first_octave -1 \
    --SiftExtraction.peak_threshold 0.002 \
    --SiftExtraction.edge_threshold 20

echo "🔗 步骤 4/5: COLMAP顺序匹配..."
colmap sequential_matcher \
    --database_path "$DATABASE_PATH" \
    --SiftMatching.use_gpu 0 \
    --SiftMatching.max_ratio 0.85 \
    --SiftMatching.max_distance 0.75 \
    --SequentialMatching.overlap 20 \
    --SequentialMatching.quadratic_overlap 1

echo "📐 步骤 5/5: COLMAP Bundle adjustment..."
colmap mapper \
    --database_path "$DATABASE_PATH" \
    --image_path "$OUTPUT_IMAGES_DIR" \
    --output_path "$SPARSE_DIR" \
    --Mapper.ba_refine_focal_length 1 \
    --Mapper.ba_refine_principal_point 0 \
    --Mapper.ba_refine_extra_params 0 \
    --Mapper.min_num_matches 8 \
    --Mapper.init_min_num_inliers 30 \
    --Mapper.abs_pose_min_num_inliers 10 \
    --Mapper.abs_pose_min_inlier_ratio 0.15 \
    --Mapper.filter_max_reproj_error 8 \
    --Mapper.init_max_reg_trials 5

echo "📄 转换模型格式..."
colmap model_converter \
    --input_path "$SPARSE_DIR/0" \
    --output_path "$SPARSE_DIR/0" \
    --output_type TXT

echo "✅ 视频到3D重建完成!"
echo ""
echo "📊 重建统计:"
if [ -f "$SPARSE_DIR/0/images.txt" ]; then
    cameras=$(grep -v "^#" "$SPARSE_DIR/0/images.txt" | wc -l)
    echo "相机数量: $cameras"
else
    echo "相机数量: 0 (重建失败)"
fi

if [ -f "$SPARSE_DIR/0/points3D.txt" ]; then
    points=$(grep -v "^#" "$SPARSE_DIR/0/points3D.txt" | wc -l)
    echo "3D点数量: $points"
    
    if [ "$points" -lt 3000 ]; then
        echo "⚠️  3D点数量较少，建议："
        echo "   1. 降低提取帧率 (当前: ${FPS}fps)"
        echo "   2. 检查视频质量和内容"
        echo "   3. 确保视频有足够的相机运动"
    fi
else
    echo "3D点数量: 0 (重建失败)"
fi

echo ""
echo "📁 输出文件位置:"
echo "   原始图片: $IMAGES_DIR"
echo "   COLMAP结果: $OUTPUT_DIR_3D"
echo "   相机参数: $SPARSE_DIR/0/cameras.txt"
echo "   图像位姿: $SPARSE_DIR/0/images.txt"
echo "   3D点云: $SPARSE_DIR/0/points3D.txt" 