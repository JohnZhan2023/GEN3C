import torch
import argparse

def merge_gaussian_models(pt_file1: str, pt_file2: str, output_file: str):
    # 加载两个模型
    print(f"Loading {pt_file1} (as object)...")
    ckpt1 = torch.load(pt_file1, map_location='cuda')
    print(f"Loading {pt_file2} (as environment)...")
    ckpt2 = torch.load(pt_file2, map_location='cuda')
    
    # 获取两个模型的splats
    splats1 = ckpt1['splats']
    splats2 = ckpt2['splats']
    
    # 创建新的合并字典
    merged_splats = {}
    
    # 对每个属性进行合并
    for key in splats1.keys():
        if key not in splats2:
            print(f"Warning: key '{key}' not in model 2, skipping.")
            continue
        print(f"Merging {key}...")
        # 直接在tensor层面拼接
        merged_splats[key] = torch.cat([splats1[key], splats2[key]], dim=0)

    # 添加 'type' 属性来区分物体和环境
    num_gaussians1 = splats1['means'].shape[0]
    num_gaussians2 = splats2['means'].shape[0]
    
    # 0 代表物体, 1 代表环境
    type1 = torch.zeros(num_gaussians1, 1, device='cuda', dtype=torch.long)
    type2 = torch.ones(num_gaussians2, 1, device='cuda', dtype=torch.long)
    
    print("Adding 'type' attribute (0 for object, 1 for environment)...")
    merged_splats['type'] = torch.cat([type1, type2], dim=0)
        
    # 创建新的checkpoint
    merged_ckpt = {
        'step': max(ckpt1.get('step', 0), ckpt2.get('step', 0)),  # 使用较大的步数
        'splats': merged_splats
    }
    
    # 打印信息
    print(f"\nModel 1 (object) has {num_gaussians1} gaussians")
    print(f"Model 2 (environment) has {num_gaussians2} gaussians")
    print(f"Merged model has {len(merged_splats['means'])} gaussians")
    
    # 保存合并后的模型
    print(f"\nSaving merged model to {output_file}...")
    torch.save(merged_ckpt, output_file)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge two Gaussian Splatting model checkpoints. Model 1 is treated as the object, Model 2 as the environment.")
    parser.add_argument("--model1", type=str, required=True, help="Path to object model checkpoint (will be assigned type 0)")
    parser.add_argument("--model2", type=str, required=True, help="Path to environment model checkpoint (will be assigned type 1)")
    parser.add_argument("--output", type=str, required=True, help="Path to save merged model")
    
    args = parser.parse_args()
    
    merge_gaussian_models(args.model1, args.model2, args.output) 