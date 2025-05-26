import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import random


# 归一化到 [0, 1] 并转换为灰度图像
def normalize_and_grayscale(image, label):
    image = tf.image.rgb_to_grayscale(image)
    return image / 255.0, label

# 数据增强
def augment_image(image, label):

    # 转换为三通道以兼容后续操作
    image =tf.repeat(image, 3, axis=-1)
    
    # 颜色空间增强
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    
    # 几何变换增强
    # 随机旋转（±10度）
    angle = tf.random.uniform([], -10.0, 10.0) * (np.pi/180)
    image = tf.image.rot90(image, k=tf.cast(angle/(np.pi/2), tf.int32) % 4)
    
    # 随机裁剪（保留85-100%区域）
    crop_size = tf.random.uniform([], 0.85, 1.0)
    image = tf.image.central_crop(image, central_fraction=crop_size)
    image = tf.image.resize(image, (28, 28))
    
    # 恢复单通道并确保数值范围
    image = tf.image.rgb_to_grayscale(image)
    image = tf.clip_by_value(image, 0.0, 1.0)
    
    return image, label

# 打乱数据
def shuffle_data(images, labels):
    indices = np.arange(len(images))
    np.random.shuffle(indices)
    return images[indices], labels[indices]


#加载模型需要的mnist数据集和自定义数据集
def data_loading():
    (image_train_mnist, label_train_mnist), (image_val_mnist, label_val_mnist) = tf.keras.datasets.mnist.load_data()
    
    #将颜色反转，因为mnist数据集是黑底白字，而自定义数据集是白底黑字
    image_train_mnist = 255 - image_train_mnist
    image_val_mnist = 255 - image_val_mnist

    # 归一化并添加通道维度
    image_train_mnist = (image_train_mnist / 255.0)[..., tf.newaxis]  # 形状 (60000, 28, 28, 1)
    image_val_mnist = (image_val_mnist / 255.0)[..., tf.newaxis]      # 形状 (10000, 28, 28, 1)

    # mnist数据增强
    image_train_mnist = tf.data.Dataset.from_tensor_slices((image_train_mnist, label_train_mnist))
    image_train_mnist = image_train_mnist.map(augment_image)
    image_train_mnist, label_train_mnist = zip(*list(image_train_mnist.as_numpy_iterator()))
    image_train_mnist = np.array(image_train_mnist)
    label_train_mnist = np.array(label_train_mnist)

    # 加载自定义数据集
    data_dir = 'model\data'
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

    # 对自定义训练集进行数据增强
    my_train_dataset = my_train_dataset.map(augment_image)

    # 转换为 NumPy 数组（修复：收集所有批次）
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