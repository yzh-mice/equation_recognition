import cv2
import numpy as np
from typing import Tuple, List
import matplotlib.pyplot as plt

def load_image(image_path: str) -> np.ndarray:
    """加载图像并转换为RGB格式"""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法加载图像: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def preprocess_image(
    image: np.ndarray,
    blur_kernel: Tuple[int, int] = (3, 3),
    block_size: int = 11,
    c_value: int = 2,
    gaussian_blur: bool = True,
    blur_size: Tuple[int, int] = (27, 27)
) -> np.ndarray:
    # 灰度化（高斯模糊，虽然不清楚是什么但是很重要）
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if gaussian_blur:
        gray = cv2.GaussianBlur(gray, blur_size, 0)

    # 自适应阈值二值化
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        c_value
    )

    # 形态学闭操作
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, blur_kernel)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # 可视化处理后的图像
    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(thresh, cmap='gray')
    plt.title('Adaptive Thresholding')
    plt.axis('off')

    return cleaned

