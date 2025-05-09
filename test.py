import tensorflow as tf
from keras.models import load_model
import sys
import os
from tkinter import Tk, filedialog
import matplotlib.pyplot as plt

# 获取项目根目录
project_root = os.path.abspath(os.path.dirname(__file__))

# 将项目根目录添加到 sys.path
sys.path.append(project_root)

# 导入拆分后的模块
from image_processing.detector import detect_characters
from image_processing.visualize import visualize_results
from image_processing.image_processor import preprocess_image, load_image
from image_processing.char_processor import process_and_save_chars

# ------------------------- 主流程示例 -------------------------
if __name__ == "__main__":
    try:
        # 1. 加载模型
        model = load_model('my_model')
        print("Model input shape:", model.input_shape)

        # 2. 创建隐藏的Tkinter根窗口
        root = Tk()
        root.withdraw()  # 隐藏主窗口

        # 弹出文件选择对话框
        image_path = filedialog.askopenfilename(
            title="选择要识别的图片",
            filetypes=[("JPEG files", "*.jpg"), ("All files", "*.*")],
            initialdir=os.path.join(project_root, "data", "camera")  # 默认打开相机目录
        )

        if not image_path:  # 用户取消了选择
            raise FileNotFoundError("未选择图片")

        print(f"正在处理选中的图片：{image_path}")
        img = load_image(image_path)

        # 3. 预处理（后续代码保持不变）
        processed = preprocess_image(img)

        # 4. 字符检测并分组
        grouped_expressions = detect_characters(processed)

        # 5. 识别每个等式
        for row_idx, row in enumerate(grouped_expressions):
            print(f"Row {row_idx + 1}:")
            for expr_idx, expr_boxes in enumerate(row):
                print(f"  Expression {expr_idx + 1}:")
                saved_chars = process_and_save_chars(processed, expr_boxes)

                # 可视化每个算式
                visualize_results(img, expr_boxes, saved_chars)

                # 识别等式中的字符
                equation = ""
                for idx, char_img in enumerate(saved_chars):
                    # 预测
                    prediction = model.predict(char_img)
                    predicted_class = tf.argmax(prediction, axis=1).numpy()[0]
                    equation += str(predicted_class) + " "  # 在每个字符索引后添加一个空格

                # 输出识别结果
                print(f"  Recognized Equation: {equation.strip()}")  # 使用 strip() 去掉末尾多余的空格

    except FileNotFoundError as fnfe:
        print(f"操作取消: {str(fnfe)}")
    except ValueError as ve:
        print(f"值错误: {str(ve)}")
    except FileNotFoundError as fnfe:
        print(f"文件未找到: {str(fnfe)}")
    except Exception as e:
        print(f"发生未知错误: {str(e)}")