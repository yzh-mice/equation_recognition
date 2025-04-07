import cv2
import numpy as np
from typing import Tuple, List



def detect_characters(
    binary_image: np.ndarray,
    min_area: int = 100,
    aspect_ratio_range: Tuple[float, float] = (0.05, 10.0),
    height_ratio: float = 0.2,  # 行分组的容差比例
    gap_ratio: float = 1.5  # 算式分组的间距比例
) -> List[List[List[Tuple[int, int, int, int]]]]:
    """检测并按行和算式分组返回字符边界框"""
    contours, _ = cv2.findContours(
        binary_image,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    char_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        aspect_ratio = w / float(h) if h != 0 else 0

        if (area > min_area and
                aspect_ratio_range[0] < aspect_ratio < aspect_ratio_range[1]):
            char_boxes.append((x, y, w, h))

    # 按行分组字符边界框
    grouped_rows = sort_char_boxes(char_boxes, height_ratio)

    # 在每行内按算式分组
    grouped_expressions = [group_expressions(row, gap_ratio) for row in grouped_rows]
    return grouped_expressions

def sort_char_boxes(
    char_boxes: List[Tuple[int, int, int, int]],
    height_ratio: float = 0.2  # 容差为字符高度的比例
) -> List[List[Tuple[int, int, int, int]]]:
    # 计算字符高度的平均值
    heights = [h for _, _, _, h in char_boxes]
    avg_height = sum(heights) / len(heights)
    vertical_tolerance = avg_height * height_ratio  # 动态计算容差

    # 按 y 坐标排序
    char_boxes = sorted(char_boxes, key=lambda b: b[1])

    # 按行分组
    rows = []
    current_row = [char_boxes[0]]  # 初始化第一行
    for box in char_boxes[1:]:
        # 如果当前字符的 y 坐标与当前行的 y 坐标差值小于容差，则加入当前行
        if abs(box[1] - current_row[-1][1]) < vertical_tolerance:
            current_row.append(box)
        else:
            # 否则，保存当前行并开始新的一行
            rows.append(current_row)
            current_row = [box]
    rows.append(current_row)  # 添加最后一行

    # 在每一行内按 x 坐标排序
    sorted_boxes = []
    for row in rows:
        sorted_boxes.append(sorted(row, key=lambda b: b[0]))

    return sorted_boxes

def group_expressions(
    char_boxes: List[Tuple[int, int, int, int]],
    gap_ratio: float = 1.5  # 间距阈值为字符宽度的倍数
) -> List[List[Tuple[int, int, int, int]]]:
    """在一行内按水平间距分组字符，返回多个算式"""
    if not char_boxes:
        return []

    # 按 x 坐标排序
    char_boxes = sorted(char_boxes, key=lambda b: b[0])

    # 计算平均字符宽度
    widths = [w for _, _, w, _ in char_boxes]
    avg_width = sum(widths) / len(widths)
    gap_threshold = avg_width * gap_ratio  # 动态计算间距阈值

    # 按间距分组
    expressions = []
    current_expr = [char_boxes[0]]  # 初始化第一个算式
    for box in char_boxes[1:]:
        # 如果当前字符与前一个字符的间距大于阈值，则开始一个新算式
        if box[0] - (current_expr[-1][0] + current_expr[-1][2]) > gap_threshold:
            expressions.append(current_expr)
            current_expr = [box]
        else:
            current_expr.append(box)
    expressions.append(current_expr)  # 添加最后一个算式

    return expressions
