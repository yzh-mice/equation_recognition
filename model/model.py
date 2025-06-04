# coding=utf-8
import tensorflow as tf
from tensorflow.keras import layers, regularizers
import numpy as np
import matplotlib.pyplot as plt
import random
from data_loader import data_loading


# 定义字符映射，用于可视化
class_names_map = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4',
    5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: ')',
    11: '(',
    12: '/',
    13: '*',
    14: '+',
    15: '-',
    16: '=',
    17: 'y',
    18: 'z'
}
class_names_list = [class_names_map[i] for i in range(16)]


# 构建并编译模型
def build_and_compile_model(input_shape=(28, 28, 1), num_classes=19):
    # 分层差异化正则化配置
    conv_reg = regularizers.l2(1e-4)    # 卷积层较小正则化
    dense_reg = regularizers.l2(1e-3)   # 全连接层较强正则化
    last_reg = regularizers.l2(1e-4)    # 输出层轻微正则化

    model = tf.keras.Sequential([
        # 卷积块1 (加入BN和SpatialDropout)
        layers.Conv2D(32, 3, padding='same', activation='relu', input_shape=input_shape, kernel_regularizer=conv_reg),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.SpatialDropout2D(0.2),  # 空间Dropout更适合卷积层

        # 卷积块2
        layers.Conv2D(64, 3, padding='same', activation='relu', kernel_regularizer=conv_reg),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.SpatialDropout2D(0.2),

        # 卷积块3
        layers.Conv2D(128, 3, padding='same', activation='relu', kernel_regularizer=conv_reg),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),  # 替代Flatten减少参数量
        layers.Dropout(0.3),

        # 全连接层
        layers.Dense(256, activation='relu', kernel_regularizer=dense_reg),
        layers.BatchNormalization(),
        layers.Dropout(0.5),  # 全连接层使用更高Dropout率

        # 输出层 (使用softmax激活，因此损失函数from_logits=False)
        layers.Dense(num_classes, activation='softmax', kernel_regularizer=last_reg)
    ])

    # 使用Adam优化器
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)

    # 编译模型
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=['accuracy']
    )
    return model

# 训练模型
def train_model(model, train_data, val_data, epochs=10, batch_size=32):
    (x_train, y_train), (x_val, y_val) = train_data, val_data
    
    # 转换为TensorFlow Dataset，并进行预处理
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = train_ds.shuffle(len(x_train)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val))
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    print("\n--- Model Training ---")
    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        verbose=1 # 显示训练进度
    )
    return history

# 绘制训练历史
def plot_training_history(history):
    """绘制训练和验证的损失和准确率曲线。"""
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    accuracy = history.history['accuracy']
    val_accuracy = history.history['val_accuracy']
    epochs_range = range(1, len(loss) + 1)
   
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, accuracy, label='Training Accuracy')
    plt.plot(epochs_range, val_accuracy, label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.show()

# 可视化识别结果
def visualize_results(images, true_labels, predictions, class_names=None, num_results=9, show_errors_only=False):
    if show_errors_only:
        # 找到所有错误识别的样本索引
        error_indices = np.where(true_labels != predictions)[0]
        if len(error_indices) == 0:
            print("No misclassified samples to display.")
            return
        print(f"Found {len(error_indices)} misclassified samples.")
        # 从错误样本中随机选择要显示的数量
        display_indices = random.sample(list(error_indices), min(num_results, len(error_indices)))
        plot_title_prefix = "Misclassified"
    else:
        # 随机选择要显示的样本
        display_indices = random.sample(range(len(images)), min(num_results, len(images)))
        plot_title_prefix = "Sample"

    plt.figure(figsize=(8, 8))
    # 动态调整网格大小，确保能够容纳所有要显示的图像
    num_cols = 3
    num_rows = int(np.ceil(len(display_indices) / num_cols))

    for i, idx in enumerate(display_indices):
        plt.subplot(num_rows, num_cols, i + 1)
        
        display_image = images[idx]
        if display_image.ndim == 3 and display_image.shape[-1] == 1:
            display_image = np.squeeze(display_image, axis=-1)
        
        plt.imshow(display_image, cmap='gray') 
        
        true_label_str = str(true_labels[idx])
        pred_label_str = str(predictions[idx])

        if class_names:
            true_label_str = class_names[true_labels[idx]]
            pred_label_str = class_names[predictions[idx]]
        
        # 标题显示真实标签和预测标签，并用颜色标记对错
        title_color = "green" if true_labels[idx] == predictions[idx] else "red"
        plt.title(f"True: {true_label_str}\nPred: {pred_label_str}", color=title_color)
        plt.axis('off')
    plt.tight_layout()
    plt.suptitle(f"{plot_title_prefix} Samples", y=1.02, fontsize=16) # 添加总标题
    plt.show()


# 主流程
if __name__ == "__main__":
    # 加载数据
    print("--- Loading Data ---")
    (x_train, y_train), (x_val, y_val) = data_loading()
    input_shape = x_train.shape[1:] 
    
    # 构建并编译模型
    print("\n--- Building and Compiling Model ---")
    cnn_model = build_and_compile_model(input_shape=input_shape, num_classes=19)

    # 训练模型
    history = train_model(cnn_model, 
                         train_data=(x_train, y_train),
                         val_data=(x_val, y_val),
                         epochs=10, 
                         batch_size=32) 

    # 评估模型
    print("\n--- Evaluating Model ---")
    val_loss, val_acc = cnn_model.evaluate(x_val, y_val, verbose=1)
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")

    # 绘制训练历史
    plot_training_history(history)

    


    # 保存模型
    print("\n--- Saving Model ---")
    cnn_model.save('my_model.keras') # 保存为 Keras 格式
    print("Model saved to 'my_model.keras'")

        # 过滤掉标签为17、18的样本
    mask_train = np.logical_and(y_train != 17, y_train != 18)
    x_train_no_17_18 = x_train[mask_train]
    y_train_no_17_18 = y_train[mask_train]

    mask_val = np.logical_and(y_val != 17, y_val != 18)
    x_val_no_17_18 = x_val[mask_val]
    y_val_no_17_18 = y_val[mask_val]

    # 构建并编译模型（类别数为17）
    print("\n--- Building and Compiling Model (no 17/18) ---")
    cnn_model_no_17_18 = build_and_compile_model(input_shape=input_shape, num_classes=17)

    # 训练模型
    history_no_17_18 = train_model(
        cnn_model_no_17_18,
        train_data=(x_train_no_17_18, y_train_no_17_18),
        val_data=(x_val_no_17_18, y_val_no_17_18),
        epochs=10,
        batch_size=32
    )

    # 保存模型
    cnn_model_no_17_18.save('my_model_no_17_18.keras')
