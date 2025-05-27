import tensorflow as tf
from data_loader import data_loading
import matplotlib.pyplot as plt
import random


num_classes = 17

# 构建模型
import tensorflow as tf
from tensorflow.keras import layers, regularizers

def build_model(input_shape=(28, 28, 1), num_classes=17):
    from tensorflow.keras import layers, regularizers
    # 分层差异化正则化配置
    conv_reg = regularizers.l2(1e-4)    # 卷积层较小正则化
    dense_reg = regularizers.l2(1e-3)   # 全连接层较强正则化
    last_reg = regularizers.l2(1e-4)    # 输出层轻微正则化

    model = tf.keras.Sequential([
        # 卷积块1 (加入BN和Dropout)
        layers.Conv2D(32, 3, padding='same', kernel_regularizer=conv_reg),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(),
        layers.SpatialDropout2D(0.2),  # 空间Dropout更适合卷积层

        # 卷积块2
        layers.Conv2D(64, 3, padding='same', kernel_regularizer=conv_reg),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(),
        layers.SpatialDropout2D(0.2),

        # 卷积块3
        layers.Conv2D(128, 3, padding='same', kernel_regularizer=conv_reg),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.GlobalAveragePooling2D(),  # 替代Flatten减少参数量
        layers.Dropout(0.3),

        # 全连接层
        layers.Dense(256, activation='relu', kernel_regularizer=dense_reg),
        layers.BatchNormalization(),
        layers.Dropout(0.5),  # 全连接层使用更高Dropout率

        # 输出层
        layers.Dense(num_classes, activation='softmax', kernel_regularizer=last_reg)
    ])

    # 使用Adam优化器
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=1e-3
    )

    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model



# 编译模型
def compile_model(model):
    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    return model

# 训练模型
def train_model(model, train_data, val_data, epochs=10, batch_size=32):
    (x_train, y_train), (x_val, y_val) = train_data, val_data
    
    # 转换为TensorFlow Dataset（可选但推荐）
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = train_ds.shuffle(10000).batch(batch_size)
    
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val))
    val_ds = val_ds.batch(batch_size)
    
    # 训练
    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        verbose=1
    )
    return history

# 绘制训练历史
def plot_training_history(history):
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    accuracy = history.history['accuracy']
    val_accuracy = history.history['val_accuracy']
    epochs_range = range(1, len(loss) + 1)  # 生成 epoch 范围
   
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
def visualize_results(images, predictions, class_names=None, num_results=9):
    label_mapping = {
        10: ')',
        11: '(',
        12: '/',
        13: '*',
        14: '+',
        15: '-',
        16: '='
    }
    predictions = [label_mapping.get(pred, pred) for pred in predictions]
    plt.figure(figsize=(5, 5))
    indices = random.sample(range(len(images)), num_results)
    for i, idx in enumerate(indices):
        plt.subplot(3, 3, i + 1)  # 3x3 网格
        plt.imshow(images[idx], cmap='gray')  # 如果是灰度图像，使用 cmap='gray'
        if class_names:
            plt.title(f"Pred: {class_names[predictions[idx]]}")
        else:
            plt.title(f"Pred: {predictions[idx]}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()


# 主流程
if __name__ == "__main__":
    (x_train, y_train), (x_val, y_val) = data_loading()  
    cnn_model = build_model()
    cnn_model = compile_model(cnn_model)
    history = train_model(cnn_model, 
                         train_data=(x_train, y_train),
                         val_data=(x_val, y_val),
                         epochs=10,
                         batch_size=32)
    # 使用模型预测
    predictions = tf.argmax(cnn_model.predict(x_val), axis=1).numpy()

    # 可视化预测结果
    visualize_results(x_val, predictions, num_results=9)

    # 评估模型
    val_loss, val_acc = cnn_model.evaluate(x_val, y_val, verbose=0)
    print(f"\n验证集准确率: {val_acc:.4f}")
    plot_training_history(history)

    # 保存模型
    cnn_model.save('my_model.keras')  # 保存为 Keras 格式