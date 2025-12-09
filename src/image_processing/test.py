import sys
import os
import matplotlib.pyplot as plt

# 获取项目根目录
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# 将项目根目录添加到 sys.path
sys.path.append(project_root)

# 现在可以导入 image_processing
from image_processing.detector import detect_characters
from image_processing.visualize import visualize_results
from image_processing.image_processor import preprocess_image
from image_processing.image_processor import load_image
from image_processing.char_processor import process_and_save_chars  


# ------------------------- 主流程示例 -------------------------
if __name__ == "__main__":
    try:
        # 1. 加载图像
        image_path = r"D:\USTC\CS2025\equation-recognition\test_image\test_image\test1\49.png"
        img = load_image(image_path)

        # 2. 预处理
        processed = preprocess_image(img)

        # 显示预处理后的图像
        plt.figure("Processed Image")
        plt.imshow(processed, cmap='gray')
        plt.axis('off')
        plt.show()

        # 3. 字符检测并分组
        grouped_expressions = detect_characters(processed)

        # 4. 处理并保存每个算式的字符
        for row_idx, row in enumerate(grouped_expressions):
            print(f"Row {row_idx + 1}:")
            for expr_idx, expr_boxes in enumerate(row):
                print(f"  Expression {expr_idx + 1}:")
                saved_chars = process_and_save_chars(processed, expr_boxes)

                
                visualize_results(img, expr_boxes, saved_chars)

    except ValueError as ve:
        print(f"值错误: {str(ve)}")
    except FileNotFoundError as fnfe:
        print(f"文件未找到: {str(fnfe)}")
    except Exception as e:
        print(f"发生未知错误: {str(e)}")