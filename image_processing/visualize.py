import cv2
import numpy as np
from typing import Tuple, List
import matplotlib.pyplot as plt

def visualize_results(
    image: np.ndarray,
    char_boxes: List[Tuple[int, int, int, int]],
    saved_chars: List[np.ndarray],
    predicted_classes: List[int] = None,
    figsize: Tuple[int, int] = (10, 6)
):
    """可视化检测结果并显示分割字符"""
    # 可视化字符边界框
    output = image.copy()
    for i, (x, y, w, h) in enumerate(char_boxes):
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(output, str(i), (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    num_chars = len(saved_chars)
    cols = 10  # 每行显示的字符数
    rows = (num_chars + cols - 1) // cols  # 计算需要的行数

    fig, axes = plt.subplots(2, 1, figsize=figsize)
    axes[0].imshow(output)
    axes[0].set_title("Detected Characters")
    axes[0].axis('off')

    # 显示分割出的字符
    for i in range(num_chars):
        ax = fig.add_subplot(rows + 1, cols, i + cols + 1)
        # 去掉多余维度并还原像素值
        char_image = (saved_chars[i][0, :, :, 0] * 255).astype(np.uint8)
        ax.imshow(char_image, cmap='gray')
        if predicted_classes:
            ax.set_title(f"Pred: {predicted_classes[i]}")
        ax.axis('off')
    plt.suptitle("Segmented Characters")
    plt.show()