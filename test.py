"""现在这个文件什么用也没有"""


import tensorflow as tf
from keras.models import load_model
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# 获取项目根目录
project_root = os.path.abspath(os.path.dirname(__file__))

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 禁用 INFO 日志
# 将项目根目录添加到 sys.path
sys.path.append(project_root)

# 导入拆分后的模块
from image_processing.detector import detect_characters
from image_processing.visualize import visualize_results
from image_processing.image_processor import preprocess_image, load_image
from image_processing.char_processor import process_and_save_chars
from calculator.calculator import calculate

def main():
    try:
        # 1. 加载模型
        model = load_model('my_model')

        # 2. 加载图像
        image_path = r"test_image\20250504163445.jpg"
        img = load_image(image_path)

        # 3. 预处理
        processed = preprocess_image(img)

        # 4. 字符检测并分组
        grouped_expressions = detect_characters(processed)

        # 5. 处理每个等式
        for row_idx, row in enumerate(grouped_expressions):
            print(f"Row {row_idx + 1}:")
            for expr_idx, expr_boxes in enumerate(row):
                print(f"  Expression {expr_idx + 1}:")
                process_expression(model, processed, expr_boxes, img)

    except ValueError as ve:
        print(f"值错误: {str(ve)}")
    except FileNotFoundError as fnfe:
        print(f"文件未找到: {str(fnfe)}")
    except Exception as e:
        print(f"发生未知错误: {str(e)}")


if __name__ == "__main__":
    main()