from pathlib import Path
from hloc import extract_features, match_features, reconstruction, pairs_from_retrieval

def run_hloc_sfm(
    images_dir,
    outputs_dir,
    feature_type="superpoint_aachen",
    matcher_type="superglue",
    retrieval_type="netvlad",
    num_matched=5,
    sfm_dir_name="sfm_superpoint+superglue"
):
    """
    利用 hloc 自动完成 SfM 重建，输出 COLMAP 文件夹。
    Args:
        images_dir (str or Path): 输入图片文件夹
        outputs_dir (str or Path): 输出文件夹
        feature_type (str): 局部特征类型
        matcher_type (str): 匹配器类型
        retrieval_type (str): 检索类型
        num_matched (int): 每张图片检索的相似图片数
        sfm_dir_name (str): SfM 输出子文件夹名
    Returns:
        Path: COLMAP 模型输出文件夹路径
    """
    images = Path(images_dir)
    outputs = Path(outputs_dir)
    outputs.mkdir(parents=True, exist_ok=True)
    sfm_pairs = outputs / f"pairs-{retrieval_type}.txt"
    sfm_dir = outputs / sfm_dir_name

    # 配置
    retrieval_conf = extract_features.confs[retrieval_type]
    feature_conf = extract_features.confs[feature_type]
    matcher_conf = match_features.confs[matcher_type]

    # 1. 全局特征提取与图片检索
    retrieval_path = extract_features.main(retrieval_conf, images, outputs)
    pairs_from_retrieval.main(retrieval_path, sfm_pairs, num_matched=num_matched)

    # 2. 局部特征提取与匹配
    feature_path = extract_features.main(feature_conf, images, outputs)
    match_path = match_features.main(
        matcher_conf, sfm_pairs, feature_conf["output"], outputs
    )

    # 3. SfM 重建
    model = reconstruction.main(
        sfm_dir,
        images,
        sfm_pairs,
        feature_path,
        match_path
    )
    return sfm_dir


if __name__ == "__main__":
    images_dir = Path("3d_result/jam_exp/3d/images")
    outputs_dir = Path("3d_result/jam_exp/hloc_sfm")
    run_hloc_sfm(images_dir, outputs_dir)