import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import random

# 归一化到 [0, 1] 并转换为灰度图像
def normalize_and_grayscale(image, label):
    image = tf.image.rgb_to_grayscale(image)
    image = image / 255.0
    return image, label

# 形态学膨胀操作，加粗线条
def thicken_image(image, label):
    # 反转颜色：黑字为1，白为0
    image = 1.0 - image
    image_shape = tf.shape(image)
    image_rank = tf.rank(image)
    def expand():
        return tf.expand_dims(image, 0)
    def no_expand():
        return image
    image = tf.cond(image_rank == 3, expand, no_expand)
    image = tf.nn.pool(
        input=image,
        window_shape=[2, 2],
        pooling_type='MAX',
        strides=[1, 1],
        padding='SAME'
    )
    # 去掉batch维
    image = tf.cond(image_rank == 3, lambda: tf.squeeze(image, 0), lambda: image)
    # 再反转回来：黑字为0，白为1
    image = 1.0 - image
    return image, label

# 打乱数据
def shuffle_data(images, labels):
    indices = np.arange(len(images))
    np.random.shuffle(indices)
    return images[indices], labels[indices]

def rotate_image(image, angle_rad, fill_value=1.0):
    """
    使用tf.raw_ops.ImageProjectiveTransformV3实现图片旋转。
    """
    is_single_image = False
    if tf.rank(image) == 3:
        image = tf.expand_dims(image, axis=0)
        is_single_image = True

    height = tf.shape(image)[1]
    width = tf.shape(image)[2]

    cos_a = tf.cos(angle_rad)
    sin_a = tf.sin(angle_rad)

    center_x = tf.cast(width, tf.float32) / 2
    center_y = tf.cast(height, tf.float32) / 2

    # 逆变换参数
    a0 = cos_a
    a1 = sin_a
    a2 = (1 - cos_a) * center_x - sin_a * center_y
    a3 = -sin_a
    a4 = cos_a
    a5 = sin_a * center_x + (1 - cos_a) * center_y

    # 转换参数，完整8个参数，包括两个后续的0
    transforms = tf.stack([a0, a1, a2, a3, a4, a5, 0.0, 0.0])
    transforms = tf.reshape(transforms, [1,8])  # 形状为 [1,8]

    # 使用tf.raw_ops.ImageProjectiveTransformV3
    output = tf.raw_ops.ImageProjectiveTransformV3(
        images=image,
        transforms=transforms,
        output_shape=[height, width],
        fill_value=float(fill_value),
        interpolation='BILINEAR'  # 或 'NEAREST'
    )

    if is_single_image:
        output = tf.squeeze(output, axis=0)
    return output

def augment_image(image, label):
    angle = tf.random.uniform([], minval=-0.1745, maxval=0.1745)
    image = rotate_image(image, angle, fill_value=1.0)
    image = tf.image.random_brightness(image, max_delta=0.2)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    # 随机决定是否加粗
    do_thicken = tf.less(tf.random.uniform([], 0, 1.0), 0.5)  
    image, label = tf.cond(
        do_thicken,
        lambda: thicken_image(image, label),
        lambda: (image, label)
    )
    return image, label

# 加载模型需要的mnist数据集和自定义数据集
def data_loading():
    (image_train_mnist, label_train_mnist), (image_val_mnist, label_val_mnist) = tf.keras.datasets.mnist.load_data()
    
    # 将颜色反转，因为mnist数据集是黑底白字，而自定义数据集是白底黑字
    image_train_mnist = 255 - image_train_mnist
    image_val_mnist = 255 - image_val_mnist

    # 归一化并添加通道维度
    image_train_mnist = (image_train_mnist / 255.0)[..., tf.newaxis]  # (60000, 28, 28, 1)
    image_val_mnist = (image_val_mnist / 255.0)[..., tf.newaxis]      # (10000, 28, 28, 1)

    # 加载自定义数据集
    data_dir = 'equation-recognition\equation_recognition\data'
    batch_size = 32
    img_height = 28
    img_width = 28

    my_train_dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(img_height, img_width),
        batch_size=batch_size
    )

    my_val_dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(img_height, img_width),
        batch_size=batch_size
    )

    # 归一化并转换为灰度
    my_train_dataset = my_train_dataset.map(normalize_and_grayscale)
    my_val_dataset = my_val_dataset.map(normalize_and_grayscale)

    # 对训练集应用数据增强
    my_train_dataset = my_train_dataset.map(augment_image)

    # 转换为 NumPy 数组
    image_my_train, label_my_train = [], []
    for images, labels in my_train_dataset:
        image_my_train.append(images.numpy())
        label_my_train.append(labels.numpy())
    image_my_train = np.concatenate(image_my_train, axis=0)
    label_my_train = np.concatenate(label_my_train, axis=0)

    image_my_val, label_my_val = [], []
    for images, labels in my_val_dataset:
        image_my_val.append(images.numpy())
        label_my_val.append(labels.numpy())
    image_my_val = np.concatenate(image_my_val, axis=0)
    label_my_val = np.concatenate(label_my_val, axis=0)

    # 合并数据集（自定义数据集标签偏移 +10）
    label_my_train += 10
    label_my_val += 10

    image_train_combined = np.concatenate([image_train_mnist, image_my_train], axis=0)
    label_train_combined = np.concatenate([label_train_mnist, label_my_train], axis=0)
    image_val_combined = np.concatenate([image_val_mnist, image_my_val], axis=0)
    label_val_combined = np.concatenate([label_val_mnist, label_my_val], axis=0)

    # 打乱数据
    image_train_combined, label_train_combined = shuffle_data(image_train_combined, label_train_combined)
    image_val_combined, label_val_combined = shuffle_data(image_val_combined, label_val_combined)

    return (image_train_combined, label_train_combined), (image_val_combined, label_val_combined)


def visualize_samples(images, labels, class_names=None, num_samples=9):
    """随机展示样本"""
    plt.figure(figsize=(5, 5))
    # 随机选择 num_samples 个索引
    indices = random.sample(range(len(images)), num_samples)
    for i, idx in enumerate(indices):
        plt.subplot(3, 3, i + 1)  # 3x3 网格
        plt.imshow(images[idx], cmap='gray')  # 如果是灰度图像，使用 cmap='gray'
        if class_names:
            plt.title(f"Label: {class_names[labels[idx]]}")
        else:
            plt.title(f"Label: {labels[idx]}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()

 

if __name__ == '__main__':
    (train_images, train_labels), (val_images, val_labels) = data_loading()
    print(train_images.shape, train_labels.shape)
    print(val_images.shape, val_labels.shape)
    visualize_samples(val_images, val_labels, num_samples=9)
    visualize_samples(train_images, train_labels, num_samples=9)
    visualize_samples(train_images, train_labels, num_samples=9)
    visualize_samples(train_images, train_labels, num_samples=9)
