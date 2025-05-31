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
    border_size: int = 30,
    output_dir: str = "chars"
) -> List[np.ndarray]:
    all_chars = []

    for idx, (x, y, w, h) in enumerate(char_boxes):
        # 提取字符图像
        char_img = binary_image[y:y + h, x:x + w]

        # 处理粘连字符
        split_imgs = split_connected_chars(char_img)

        for sub_idx, sub_char in enumerate(split_imgs):
            # 计算扩展边框的大小
            top_border = border_size
            bottom_border = border_size
            left_border = border_size
            right_border = border_size

          
            bordered = cv2.copyMakeBorder(
                sub_char,
                top_border, bottom_border,
                left_border, right_border,
                cv2.BORDER_CONSTANT,
                value=0  
            )

            # 调整尺寸
            resized = cv2.resize(
                bordered,
                output_size,
                interpolation=cv2.INTER_AREA
            )
            resized = 255 - resized  # 反转颜色（黑底白字）
            resized = resized / 255.0  # 归一化到 [0, 1]
            # 添加批次维度，使其变成 (1, 28, 28, 1)
            resized = np.expand_dims(resized, axis=0)
            resized = np.expand_dims(resized, axis=-1)

            all_chars.append(resized)

    return all_chars

def recognize_equation(model, saved_chars):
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