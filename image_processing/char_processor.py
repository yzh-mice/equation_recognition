import cv2
import numpy as np
from typing import Tuple, List


def split_connected_chars(
    char_img: np.ndarray,
    min_gap: int = 2
) -> List[np.ndarray]:
    vertical_proj = np.sum(char_img, axis=0)

    split_points = []
    in_zero = False
    zero_start = 0

    for i in range(len(vertical_proj)):
        if vertical_proj[i] == 0:
            if not in_zero:
                zero_start = i
                in_zero = True
        else:
            if in_zero and (i - zero_start) > min_gap:
                split_points.append((zero_start + i) // 2)
            in_zero = False

    if not split_points:
        return [char_img]

    # 执行分割
    split_imgs = []
    start = 0
    for p in split_points:
        split_imgs.append(char_img[:, start:p])
        start = p
    split_imgs.append(char_img[:, start:])
    return split_imgs


def process_and_save_chars(
    binary_image: np.ndarray,
    char_boxes: List[Tuple[int, int, int, int]],
    output_size: Tuple[int, int] = (28, 28),
    output_dir: str = "chars",
    expand: int = 5
) -> List[np.ndarray]:
    all_chars = []

    h_img, w_img = binary_image.shape

    for idx, (x, y, w, h) in enumerate(char_boxes):
        # 先提取字符图像
        char_img = binary_image[y:y + h, x:x + w]
        expand = max(1, int(max(w, h) / 10))
        # 在字符图像四周做padding扩展
        char_img = cv2.copyMakeBorder(
            char_img,
            top=expand, bottom=expand, left=expand, right=expand,
            borderType=cv2.BORDER_CONSTANT,
            value=0  # 黑色填充
        )

        # 处理粘连字符
        split_imgs = split_connected_chars(char_img)

        for sub_char in split_imgs:
            if sub_char.shape[0] < 3 or sub_char.shape[1] < 3:
                continue

            # 获取原始宽高
            h, w = sub_char.shape[:2]
            # 计算缩放比例，保持长宽比
            scale = min(output_size[0] / h, output_size[1] / w)
            new_h = int(h * scale)
            new_w = int(w * scale)
    
            # 按比例缩放
            resized = cv2.resize(sub_char, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
            # 计算边界填充（补白）
            delta_w = output_size[1] - new_w
            delta_h = output_size[0] - new_h
            top = delta_h // 2
            bottom = delta_h - top
            left = delta_w // 2
            right = delta_w - left
    
            # 填充矩阵
            padded = cv2.copyMakeBorder(
                resized,
                top=top,
                bottom=bottom,
                left=left,
                right=right,
                borderType=cv2.BORDER_CONSTANT,
                value=0  # 黑色背景
            )
    
            # 反色
            padded = 255 - padded
    
            # 归一化
            normalized = padded / 255.0
    
            # 调整成模型输入格式
            normalized = np.expand_dims(normalized, axis=0)
            normalized = np.expand_dims(normalized, axis=-1)
    
            # 添加到列表
            all_chars.append(normalized)

    return all_chars

def recognize_equation(model, saved_chars, mode):
    """
    识别等式中的字符，返回完整的数学表达式（支持批量预测）
    :param model: 训练好的字符识别模型
    :param saved_chars: 提取的字符图像列表
    :return: 识别出的数学表达式
    """
    LABEL_MAPPING = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4',
    5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: ')', 11: '(', 12: '/', 13: '*', 14: '+', 15: '-', 16: '=',17: 'y', 18: 'z'
}


    if not saved_chars:
        return ""

    # 将字符图像整理为批量输入的数组
    batch_input = np.array(saved_chars)
    if batch_input.ndim == 5:  # 如果多了一维，调整形状
        batch_input = np.squeeze(batch_input, axis=1)

    # 批量预测
    predictions = model.predict(batch_input)

    # 解析预测结果
    equation = ""
    for prediction in predictions:

        if mode != "方程":# 如果不是方程模式，不识别为未知数
            prediction[17] = 0
            prediction[18] = 0

        predicted_class = np.argmax(prediction)  # 获取概率最大的类别编号
        predicted_char = LABEL_MAPPING.get(predicted_class, '?')  # 映射类别编号到字符
        equation += predicted_char

    return equation

def process_expression(model, processed_image, expr_boxes, original_image):
    """
    处理单个算式：识别字符、计算结果并可视化
    :param model: 训练好的字符识别模型
    :param processed_image: 预处理后的图像
    :param expr_boxes: 当前算式的字符边界框
    :param original_image: 原始图像
    """
    # 提取字符图像
    saved_chars = process_and_save_chars(processed_image, expr_boxes)

    # 可视化算式
    visualize_results(original_image, expr_boxes, saved_chars)

    # 识别等式
    equation = recognize_equation(model, saved_chars)
    print(f"    Recognized Equation: {equation}")

    # 计算结果
    try:
        result = calculate(equation)
        print(f"    Calculated Result: {result}\n")
    except ValueError as calc_error:
        print(f"    Calculation Error: {calc_error}\n")