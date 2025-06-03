from typing import List, Tuple
import cv2
import numpy as np

def merge_horizontal_overlap(
    boxes: List[Tuple[int, int, int, int]],
    overlap_threshold: float = 0.3  # 水平方向重叠比例的最小值
) -> List[Tuple[int, int, int, int]]:
    """
    合并水平方向重叠的边界框
    参数说明：
    - overlap_threshold: 当两个框的水平重叠比例大于该值时合并
    """
    if not boxes:
        return []

    # 按 x 坐标排序
    sorted_boxes = sorted(boxes, key=lambda b: b[0])
    merged = [list(sorted_boxes[0])]  # 使用 list 便于修改

    for current in sorted_boxes[1:]:
        last = merged[-1]
        x1, y1, w1, h1 = last
        x2, y2, w2, h2 = current

        # 计算水平重叠宽度
        overlap_width = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
        min_width = min(w1, w2)

        # 计算水平重叠比例
        horizontal_overlap_ratio = overlap_width / min_width

        # 合并条件：水平重叠比例大于等于阈值
        if horizontal_overlap_ratio >= overlap_threshold:
            # 计算合并后的新坐标
            new_x = min(x1, x2)
            new_y = min(y1, y2)
            new_w = max(x1 + w1, x2 + w2) - new_x
            new_h = max(y1 + h1, y2 + h2) - new_y
            merged[-1] = [new_x, new_y, new_w, new_h]
        else:
            merged.append(list(current))

    return [tuple(box) for box in merged]

def detect_characters(
    binary_image: np.ndarray,
    min_area: int = 15,
    aspect_ratio_range: Tuple[float, float] = (0.1, 20.0),
    row_overlap_ratio: float = 0.05,      # 行合并垂直重叠阈值
    char_merge_threshold: float = 0.3    # 字符合并水平阈值
) -> List[List[List[Tuple[int, int, int, int]]]]:
    """
    改进版字符检测流程：
    1. 检测原始边界框
    2. 垂直方向合并为行
    3. 每行内水平合并相邻字符
    4. 按间距分组算式
    """
    # 步骤1：检测初始边界框
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect_ratio = w / float(h) if h != 0 else 0
        if area > min_area and aspect_ratio_range[0] < aspect_ratio < aspect_ratio_range[1]:
            boxes.append((x, y, w, h))

    # 步骤2：垂直方向行分组
    rows = []
    for box in sorted(boxes, key=lambda b: b[1]):
        found = False
        for i, row in enumerate(rows):
            # 计算垂直重叠率
            y_overlap = min(box[1]+box[3], row[0][1]+row[0][3]) - max(box[1], row[0][1])
            if y_overlap / box[3] > row_overlap_ratio:
                rows[i].append(box)
                found = True
                break
        if not found:
            rows.append([box])
# -------- 合并孤立小框到上方最近行 --------
    all_boxes = [box for row in rows for box in row]
    if all_boxes:
        avg_height = np.mean([b[3] for b in all_boxes])
        min_height_ratio = 0.5
        max_vertical_gap = avg_height * 0.5  # 放宽纵向距离

        for row_idx in range(1, len(rows)):
            to_remove = []
            for box in rows[row_idx]:
                # 只处理小框（点）
                if box[3] < avg_height * min_height_ratio:
                    box_cx = box[0] + box[2] // 2
                    # 在上方行中查找最近的字符
                    for prev_box in rows[row_idx-1]:
                        # 横向中心在上方字符左右边界内，且纵向距离在阈值内
                        if (prev_box[0] <= box_cx <= prev_box[0]+prev_box[2]) and \
                        (0 < box[1] - (prev_box[1]+prev_box[3]) < max_vertical_gap):
                            rows[row_idx-1].append(box)
                            to_remove.append(box)
                            break
            # 从当前行中移除已合并的小框
            for box in to_remove:
                rows[row_idx].remove(box)

# -------- 合并结束 --------
    # 每行内水平合并
    merged_rows = []
    for row in rows:
        # 先按 x 坐标排序再合并
        sorted_row = sorted(row, key=lambda b: b[0])
        merged = merge_horizontal_overlap(sorted_row, char_merge_threshold)
        merged_rows.append(merged)

    # 步骤4：按间距分组算式
    result = []
    for row in merged_rows:
        # 计算动态间距阈值
        avg_width = np.mean([w for _, _, w, _ in row]) if row else 0
        gap_threshold = avg_width * 3  # 1.5倍平均宽度视为不同算式

        expressions = []
        current_expr = [row[0]] if row else []
        
        for box in row[1:]:
            prev_right = current_expr[-1][0] + current_expr[-1][2]
            if box[0] - prev_right > gap_threshold:
                expressions.append(current_expr)
                current_expr = [box]
            else:
                current_expr.append(box)
        if current_expr:
            expressions.append(current_expr)
        
        result.append(expressions)

    return result

# 可视化调试函数
def visualize_merge_process(image, boxes, merged_boxes):
    """显示合并前后的对比效果"""
    debug_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    # 绘制原始框（红色）
    for (x, y, w, h) in boxes:
        cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 0, 255), 1)
    
    # 绘制合并后的框（绿色）
    for (x, y, w, h) in merged_boxes:
        cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
    
    cv2.imshow("Merge Result: Red=Original, Green=Merged", debug_img)
    cv2.waitKey(0)