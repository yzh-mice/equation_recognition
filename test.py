import tensorflow as tf
from keras.models import load_model
import sys
import os

# 获取项目根目录
project_root = os.path.abspath(os.path.dirname(__file__))

# 将项目根目录添加到 sys.path
sys.path.append(project_root)

# 现在可以导入 image_processing
from image_processing import divide 


# 加载模型
model = load_model('my_model')
print("Model input shape:", model.input_shape)

# 1. 加载图像
img = divide.load_image(r"D:\USTC\CS2025\equation-recognition\20250330100542.jpg")

# 2. 预处理
processed = divide.preprocess_image(img)

# 3. 字符检测
boxes = divide.detect_characters(processed)

# 4. 可视化
divide.visualize_results(img, boxes)

# 5. 处理并保存字符
char_images = divide.process_and_save_chars(processed, boxes)

for idx, char_img in enumerate(char_images[:10]):  # 显示前10个字符
    print(f"Image {idx} shape:", char_img.shape)  # 输出: (1, 28, 28, 1)

    # 预测
    prediction = model.predict(char_img)
    predicted_class = tf.argmax(prediction, axis=1).numpy()[0]
    print(f"Prediction for image {idx}: {prediction}")
    print(f"Predicted class for image {idx}: {predicted_class}")