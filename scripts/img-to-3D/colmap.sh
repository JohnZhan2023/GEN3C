#!/bin/bash

if [ $# -ne 2 ]; then
    echo "用法: $0 <输入图片文件夹> <输出文件夹>"
    exit 1
fi

IMAGES_DIR="$1"
OUTPUT_DIR="$2"
OUTPUT_DIR_BACKGROUND="${OUTPUT_DIR}/background"
OUTPUT_DIR_FOREGROUND="${OUTPUT_DIR}/foreground"
DATABASE_PATH="${OUTPUT_DIR_BACKGROUND}/database.db"
SPARSE_DIR="${OUTPUT_DIR_BACKGROUND}/sparse"
OUTPUT_IMAGES_DIR="${OUTPUT_DIR_BACKGROUND}/images"

export QT_QPA_PLATFORM=offscreen

echo "🔍 开始Sequential COLMAP处理（适合视频序列）..."

# 清理之前的结果
rm -rf "$OUTPUT_DIR_BACKGROUND"
rm -rf "$OUTPUT_DIR_FOREGROUND"
mkdir -p "$OUTPUT_DIR_BACKGROUND" "$OUTPUT_DIR_FOREGROUND" "$SPARSE_DIR" "$OUTPUT_IMAGES_DIR"
cp -r "$IMAGES_DIR"/* "$OUTPUT_IMAGES_DIR"/

# 创建factor符号链接
for factor in 2 4 8; do
    ln -sf "images" "${OUTPUT_DIR}/images_${factor}"
done

echo "🔧 步骤 1/4: 特征提取（宽松参数）..."
colmap feature_extractor \
    --database_path "$DATABASE_PATH" \
    --image_path "$OUTPUT_IMAGES_DIR" \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model SIMPLE_RADIAL \
    --SiftExtraction.use_gpu 0 \
    --SiftExtraction.max_image_size 2400 \
    --SiftExtraction.max_num_features 8192 \
    --SiftExtraction.first_octave -1 \
    --SiftExtraction.peak_threshold 0.002 \
    --SiftExtraction.edge_threshold 20

echo "🔗 步骤 2/4: 顺序匹配（视频序列优化）..."
colmap sequential_matcher \
    --database_path "$DATABASE_PATH" \
    --SiftMatching.use_gpu 0 \
    --SiftMatching.max_ratio 0.85 \
    --SiftMatching.max_distance 0.75 \
    --SequentialMatching.overlap 20 \
    --SequentialMatching.quadratic_overlap 1

echo "📐 步骤 3/4: Bundle adjustment（宽松参数）..."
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

echo "📄 步骤 4/4: 模型转换..."
colmap model_converter \
    --input_path "$SPARSE_DIR/0" \
    --output_path "$SPARSE_DIR/0" \
    --output_type TXT

echo "✅ Sequential COLMAP处理完成!"
echo ""
echo "📊 重建统计:"
cameras=$(grep -v "^#" "$SPARSE_DIR/0/images.txt" | wc -l)
points=$(grep -v "^#" "$SPARSE_DIR/0/points3D.txt" | wc -l)
echo "相机数量: $cameras"
echo "3D点数量: $points"

if [ "$points" -lt 3000 ]; then
    echo "⚠️  3D点数量仍然较少，可能需要："
    echo "   1. 检查图像质量"
    echo "   2. 确认图像有足够重叠"
    echo "   3. 考虑使用其他重建方法"
fi


# copy the content in the background folder to the foreground folder
cp -r "$OUTPUT_DIR_BACKGROUND"/* "$OUTPUT_DIR_FOREGROUND"/