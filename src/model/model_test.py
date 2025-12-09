import tensorflow as tf
from data_loader import data_loading
from model import visualize_results, plot_training_history
import matplotlib.pyplot as plt

if __name__ == "__main__":
    # 加载数据
    (x_train, y_train), (x_val, y_val) = data_loading()

    # 加载已经训练好的模型
    model_path = 'my_model\\my_model.keras'
    try:
        cnn_model = tf.keras.models.load_model(model_path)
        print(f"成功加载模型: {model_path}")
    except Exception as e:
        print(f"加载模型失败: {e}")
        exit(1)

    # 评估模型
    val_loss, val_acc = cnn_model.evaluate(x_val, y_val, verbose=1)
    print(f"\n验证集准确率: {val_acc:.4f}")
    print(f"验证集损失: {val_loss:.4f}")

    # 可视化部分验证集结果
    visualize_results(x_val, y_val, num_results=9)
    visualize_results(x_train, y_train, num_results=9)
    visualize_results(x_train, y_train, num_results=9)
    visualize_results(x_train, y_train, num_results=9)
    visualize_results(x_train, y_train, num_results=9)
    visualize_results(x_train, y_train, num_results=9)
    visualize_results(x_train, y_train, num_results=9)

