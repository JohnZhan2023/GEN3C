import requests
import base64
import json
import yaml
import os
import argparse
from PIL import Image
import io

url = "https://api.siliconflow.cn/v1/images/generations"

# 读取并转换图片为base64格式
def image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        # 读取图片文件
        image_data = image_file.read()
        # 转换为base64
        base64_string = base64.b64encode(image_data).decode('utf-8')
        # 添加data URL前缀
        return f"data:image/jpeg;base64,{base64_string}"

def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def qwen_edit(config_path):
    # 加载配置
    config = load_config(config_path)
    
    # 获取配置信息
    work_dir = config['work_dir']
    camera_list = config['optimization_config']['camera_list']
    
    # 创建背景填充文件夹
    bg_fill_dir = os.path.join(work_dir, "background_fill")
    os.makedirs(bg_fill_dir, exist_ok=True)
    
    print(f"工作目录: {work_dir}")
    print(f"相机列表: {camera_list}")
    print(f"背景填充目录: {bg_fill_dir}")
    
    # 处理每个相机角度的图像
    for camera_idx in camera_list:
        # 构建图像路径
        image_filename = f"{camera_idx:06d}.jpg"
        image_path = os.path.join(work_dir, "3d", "images", image_filename)
        
        if not os.path.exists(image_path):
            print(f"警告: 图像文件不存在: {image_path}")
            continue
            
        print(f"\n处理相机角度 {camera_idx}: {image_filename}")
        
        # 读取原始图像以获取尺寸
        original_image = Image.open(image_path)
        original_size = original_image.size
        print(f"原始图像尺寸: {original_size}")
        
        # 转换图片为base64
        image_base64 = image_to_base64(image_path)
        print(f"图片已转换为base64格式，长度: {len(image_base64)}")

        payload = {
            "model": "Qwen/Qwen-Image-Edit",
            "prompt": "remove the boat in the center, keep everything the same, don't change anything else, especially the waves",
            "image": image_base64,  # 添加base64格式的图片
            "num_inference_steps": 10,
        }
        headers = {
            "Authorization": "Bearer sk-peggkmkktzeiwzqxkjowiwwdsdhspqkpllmculzsfstwnpul",
            "Content-Type": "application/json"
        }

        response = requests.post(url, json=payload, headers=headers)

        # 解析响应
        result = response.json()
        print("API Response:", json.dumps(result, indent=2))

        # 保存图像
        if response.status_code == 200:
            if 'data' in result and len(result['data']) > 0:
                # 获取第一个生成的图像
                image_data = result['data'][0]
                
                if 'b64_json' in image_data:
                    # 如果是base64编码的图像
                    image_b64 = image_data['b64_json']
                    image_bytes = base64.b64decode(image_b64)
                    
                    # 使用PIL处理图像
                    image = Image.open(io.BytesIO(image_bytes))
                    
                    # 转换为RGB模式（移除透明通道）
                    if image.mode == 'RGBA':
                        # 创建白色背景
                        background = Image.new('RGB', image.size, (255, 255, 255))
                        background.paste(image, mask=image.split()[-1])  # 使用alpha通道作为mask
                        image = background
                    elif image.mode != 'RGB':
                        image = image.convert('RGB')
                    
                    # 调整到原始图像尺寸
                    image = image.resize(original_size, Image.Resampling.LANCZOS)
                    print(f"调整后图像尺寸: {image.size}")
                    
                    # 保存图像
                    output_path = os.path.join(bg_fill_dir, image_filename)
                    image.save(output_path, 'JPEG', quality=95)
                    print(f"图像已保存为: {output_path}")
                    
                elif 'url' in image_data:
                    # 如果是URL链接
                    image_url = image_data['url']
                    img_response = requests.get(image_url)
                    
                    if img_response.status_code == 200:
                        image = Image.open(io.BytesIO(img_response.content))
                        
                        # 转换为RGB模式
                        if image.mode == 'RGBA':
                            background = Image.new('RGB', image.size, (255, 255, 255))
                            background.paste(image, mask=image.split()[-1])
                            image = background
                        elif image.mode != 'RGB':
                            image = image.convert('RGB')
                        
                        # 调整到原始图像尺寸
                        image = image.resize(original_size, Image.Resampling.LANCZOS)
                        
                        output_path = os.path.join(bg_fill_dir, image_filename)
                        image.save(output_path, 'JPEG', quality=95)
                        print(f"图像已保存为: {output_path}")
                    else:
                        print(f"无法下载图像: {img_response.status_code}")
                        
                else:
                    print("响应中未找到图像数据")
            else:
                print("响应中没有数据")
        else:
            print(f"API调用失败: {response.status_code}")
            print(f"错误信息: {result}")

def main():
    parser = argparse.ArgumentParser(description='使用Qwen API编辑图像，移除船只')
    parser.add_argument('--config_path', help='配置文件路径')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.config_path):
        print(f"错误: 配置文件不存在: {args.config_path}")
        return
        
    qwen_edit(args.config_path)

if __name__ == "__main__":
    main()