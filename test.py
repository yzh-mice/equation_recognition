import tensorflow as tf
from keras.models import load_model
from image_processing.divide import load_image, preprocess_image, detect_characters, process_and_save_chars, visualize_results

# 加载模型
model = load_model('my_model')

# 1. 加载图像
img = load_image(r"D:\USTC\CS2025\equation-recognition\20250318140113.jpg")

# 2. 预处理
processed = preprocess_image(img)

# 3. 字符检测
boxes = detect_characters(processed)

# 4. 可视化
visualize_results(img, boxes)


# 5. 处理并保存字符
char_images = process_and_save_chars(processed, boxes)

for idx, char_img in enumerate(char_images):
    # 将字符图像转换为TensorFlow张量
    char_img = tf.convert_to_tensor(char_img, dtype=tf.float32)
    
    # 添加通道维度，使其变成 (height, width, 1)
    char_img = tf.expand_dims(char_img, axis=-1)
    
    # 调整大小
    char_img = tf.image.resize(char_img, [28, 28])
    char_img = char_img / 255.0  # 归一化到 [0, 1]

    # 添加批次维度，使其变成 (1, 28, 28, 1)
    char_img = tf.expand_dims(char_img, axis=0)

    print(f"Image {idx} shape:", char_img.shape)  # 输出: (1, 28, 28, 1)

    # 预测
    prediction = model.predict(char_img)
    predicted_class = tf.argmax(prediction, axis=1).numpy()[0]
    print(f"Prediction for image {idx}: {prediction}")
    print(f"Predicted class for image {idx}: {predicted_class}")