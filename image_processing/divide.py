import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import tensorflow as tf

def load_image(image_path: str) -> np.ndarray:
    """加载图像并转换为RGB格式"""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法加载图像: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

#图像预处理
def preprocess_image(
    image: np.ndarray, 
    blur_kernel: Tuple[int, int] = (3, 3),
    block_size: int = 11,
    c_value: int = 2,
    gaussian_blur: bool = True,
    blur_size: Tuple[int, int] = (5, 5)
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

def detect_characters(
    binary_image: np.ndarray,
    min_area: int = 200,
    aspect_ratio_range: Tuple[float, float] = (0.2, 2),
    vertical_tolerance: int = 20
) -> List[Tuple[int, int, int, int]]:
    """检测并返回字符边界框 (x, y, w, h)"""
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
    
    # 按行排序（允许垂直误差），然后按列排序
    char_boxes.sort(key=lambda b: (b[1]//vertical_tolerance, b[0]))
    return char_boxes

def split_connected_chars(
    char_img: np.ndarray, 
    min_gap: int = 2
) -> List[np.ndarray]:
    """使用垂直投影分割粘连字符"""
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
    border_size: int = 5,
    output_dir: str = "chars"
) -> List[np.ndarray]:
    
    all_chars = []
    
    for idx, (x, y, w, h) in enumerate(char_boxes):
        char_img = binary_image[y:y+h, x:x+w]
        
        # 处理粘连字符
        split_imgs = split_connected_chars(char_img)
        
        for sub_idx, sub_char in enumerate(split_imgs):
            # 添加边框
            bordered = cv2.copyMakeBorder(
                sub_char, 
                border_size, border_size, 
                border_size, border_size, 
                cv2.BORDER_CONSTANT, 
                value=0
            )
            
            # 调整尺寸
            resized = cv2.resize(
                bordered, 
                output_size, 
                interpolation=cv2.INTER_AREA
            )
            resized = 255 - resized  # 反转颜色
            resized = resized/255.0  # 归一化到 [0, 1]
            # 添加批次维度，使其变成 (1, 28, 28, 1)
            resized = np.expand_dims(resized, axis=0)
            resized = np.expand_dims(resized, axis=-1)

            all_chars.append(resized)
    
    return all_chars

def visualize_results(
    image: np.ndarray, 
    char_boxes: List[Tuple[int, int, int, int]],
    figsize: Tuple[int, int] = (10, 6)
):
    """可视化检测结果"""
    output = image.copy()
    for (x, y, w, h) in char_boxes:
        cv2.rectangle(output, (x, y), (x+w, y+h), (0, 255, 0), 2)
    
    plt.figure(figsize=figsize)
    plt.imshow(output)
    plt.axis('off')
    plt.show()



# ------------------------- 主流程示例 -------------------------
if __name__ == "__main__":
    try:
        # 1. 加载图像
        img = load_image(r"D:\USTC\CS2025\equation-recognition\20250330100542.jpg")
        
        # 2. 预处理
        processed = preprocess_image(img)
        
        # 3. 字符检测
        boxes = detect_characters(processed)
        
        # 4. 可视化
        visualize_results(img, boxes)
        
        # 5. 处理并保存字符
        saved_chars = process_and_save_chars(processed, boxes)
        
        # 显示前10个字符
        plt.figure(figsize=(10, 3))
        for i in range(min(10, len(saved_chars))):
            plt.subplot(1, 10, i+1)
            plt.imshow(saved_chars[i], cmap='gray')
            plt.axis('off')
        plt.show()
        
    except Exception as e:
        print(f"处理失败: {str(e)}")