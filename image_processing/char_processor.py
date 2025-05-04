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
