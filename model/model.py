import tensorflow as tf
from data_loader import data_loading
import matplotlib.pyplot as plt
import random


num_classes = 16

# 构建模型
def build_model(input_shape=(28, 28, 1)):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(num_classes)
    ])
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
    
    # 转换为TensorFlow Dataset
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
        15: '-'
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
    cnn_model.save('my_model')