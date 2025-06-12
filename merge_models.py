import torch
import argparse

def merge_gaussian_models(pt_file1: str, pt_file2: str, output_file: str):
    # 加载两个模型
    print(f"Loading {pt_file1}...")
    ckpt1 = torch.load(pt_file1, map_location='cuda')
    print(f"Loading {pt_file2}...")
    ckpt2 = torch.load(pt_file2, map_location='cuda')
    
    # 获取两个模型的splats
    splats1 = ckpt1['splats']
    splats2 = ckpt2['splats']
    
    # 创建新的合并字典
    merged_splats = {}
    
    # 对每个属性进行合并
    for key in splats1.keys():
        print(f"Merging {key}...")
        # 直接在tensor层面拼接
        merged_splats[key] = torch.cat([splats1[key], splats2[key]], dim=0)
        
    # 创建新的checkpoint
    merged_ckpt = {
        'step': max(ckpt1['step'], ckpt2['step']),  # 使用较大的步数
        'splats': merged_splats
    }
    
    # 打印信息
    print(f"\nModel 1 has {len(splats1['means'])} gaussians")
    print(f"Model 2 has {len(splats2['means'])} gaussians")
    print(f"Merged model has {len(merged_splats['means'])} gaussians")
    
    # 保存合并后的模型
    print(f"\nSaving merged model to {output_file}...")
    torch.save(merged_ckpt, output_file)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge two Gaussian Splatting model checkpoints")
    parser.add_argument("--model1", type=str, required=True, help="Path to first model checkpoint")
    parser.add_argument("--model2", type=str, required=True, help="Path to second model checkpoint")
    parser.add_argument("--output", type=str, required=True, help="Path to save merged model")
    
    args = parser.parse_args()
    
    merge_gaussian_models(args.model1, args.model2, args.output) 