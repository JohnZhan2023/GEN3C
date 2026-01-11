from PIL import Image
import os

def process_image(input_path, output_path=None):
    """
    处理图片：按1280:704比例裁剪后调整尺寸为1280x704
    :param input_path: 输入图片的路径（字符串）
    :param output_path: 输出图片的路径（默认在原路径后加"_processed"）
    """
    # 目标尺寸和比例
    target_width = 1280
    target_height = 704
    target_ratio = target_width / target_height  # 约1.8182

    try:
        # 打开图片
        with Image.open(input_path) as img:
            # 获取原图尺寸
            original_width, original_height = img.size
            original_ratio = original_width / original_height

            # 计算裁剪后的尺寸（保持目标比例，居中裁剪）
            if original_ratio > target_ratio:
                # 原图更宽，按目标比例计算新宽度，高度不变，裁剪左右
                new_width = int(original_height * target_ratio)
                new_height = original_height
                # 计算裁剪的起始位置（居中）
                left = (original_width - new_width) // 2
                top = 0
                right = left + new_width
                bottom = new_height
            else:
                # 原图更高，按目标比例计算新高度，宽度不变，裁剪上下
                new_width = original_width
                new_height = int(original_width / target_ratio)
                # 计算裁剪的起始位置（居中）
                left = 0
                top = (original_height - new_height) // 2
                right = new_width
                bottom = top + new_height

            # 执行裁剪（crop的参数是(left, top, right, bottom)）
            cropped_img = img.crop((left, top, right, bottom))

            # 调整尺寸为目标尺寸
            resized_img = cropped_img.resize((target_width, target_height), Image.Resampling.LANCZOS)
            # 注：Pillow 9.1.0及以上版本用Image.Resampling.LANCZOS，低版本用Image.LANCZOS

            # 处理输出路径
            if output_path is None:
                # 拆分原路径的目录、文件名和后缀
                dir_name, file_name = os.path.split(input_path)
                name, ext = os.path.splitext(file_name)
                output_path = os.path.join(dir_name, "play_doh.png")

            # 保存处理后的图片（保持原格式，PNG需特殊处理透明度）
            resized_img.save(output_path)
            print(f"图片处理完成，保存至：{output_path}")

    except FileNotFoundError:
        print(f"错误：找不到文件 '{input_path}'")
    except PermissionError:
        print(f"错误：没有权限访问文件 '{input_path}'")
    except Exception as e:
        print(f"处理图片时发生错误：{str(e)}")

# 主程序：输入图片路径并执行处理
if __name__ == "__main__":
    # 请替换为你的图片路径（例如："C:/images/photo.jpg" 或 "./test.png"）
    image_path = input("请输入图片路径：").strip()
    process_image(image_path)