# 需安装pillow、opencv-python库
import time
import cv2
import os
import tkinter as tk
from PIL import Image, ImageTk
 
 
class CameraApp:
    def __init__(self):
        # 创建界面
        self.window = tk.Tk()  # 创建一个窗口对象
        self.window.title("拍摄")  # 设置窗口标题
        self.window.geometry("700x600")  

        # 新增：创建保存目录
        self.save_dir = "./data/camera"
        try:
            os.makedirs(self.save_dir, exist_ok=True)  # 自动创建目录
        except Exception as e:
            tk.messagebox.showerror("错误", f"无法创建目录：{str(e)}")
            self.window.destroy()
            return
 
        # 创建显示拍摄照片的控件
        self.photo_label = tk.Label(self.window, width=700, height=550)  # 创建一个标签控件
        self.photo_label.pack()  # 将标签控件添加到窗口中
 
        # 创建拍照按钮
        self.take_photo_button = tk.Button(self.window, text="拍照", command=self.take_photo)  
        self.take_photo_button.pack()  
 
        # 打开摄像头
        self.cap = cv2.VideoCapture(0)  # 创建一个 VideoCapture 对象，打开默认摄像头
        _, self.frame = self.cap.read()  # 读取摄像头的一帧数据
        self.frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)  # 将 BGR 格式的图片转换为 RGB 格式

        if not self.cap.isOpened():
            print("摄像头打开错误！")
            self.window.destroy()
            return
 
        self.image_flipped = False  # 控制是否镜像照片
 
        # 设置界面保持更新
        self.update_frame()
 
        self.window.mainloop()  # 进入窗口消息循环，等待用户操作
 
    def update_frame(self):
        ret, self.frame = self.cap.read()  # 读取新的摄像头帧数据
        if not ret:  # 新增帧读取检查
            print("摄像头帧读取失败")
            return
 
        if self.image_flipped:
            self.frame = cv2.flip(self.frame, 1)  # 如果需要镜像显示照片，则在更新帧时进行翻转操作
 
        self.frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)  # 将 BGR 格式的图片转换为 RGB 格式
 
        # 将摄像头帧转为 PIL 图片格式
        pil_image = Image.fromarray(self.frame)
 
        # 将 PIL 图片转为 Tkinter 中可以显示的图片格式
        tk_image = ImageTk.PhotoImage(image=pil_image)
 
        # 更新显示照片的控件图片
        self.photo_label.configure(image=tk_image)  # 将标签控件的图片属性设置为新的图片
        self.photo_label.image = tk_image  # 将标签控件的 image 属性设置为新的图片
 
        # 循环更新帧
        self.window.after(10, self.update_frame)  # 在 10 毫秒之后调用 update_frame 函数，实现不断更新摄像头帧的效果
 
    def take_photo(self):
        # 拍照
        ret, frame = self.cap.read()  # 读取摄像头的一帧数据
        if not ret:  # 新增拍照时的帧检查
            tk.messagebox.showwarning("提示", "拍照失败，请检查摄像头")
            return
 
        if self.image_flipped:
            frame = cv2.flip(frame, 1)  # 如果需要镜像照片，则在拍照时进行翻转操作
 
        # 获取十三位时间戳
        now_time = Utils().getCurrentDateLong()  # 使用 Utils 类中的方法获取当前时间的 13 位时间戳
 
        # 保存照片，以时间戳命名
        save_path = f"{self.save_dir}/camera{now_time}.jpg"
        try:
            cv2.imwrite(save_path, frame) # 保存图片到指定路径下，以当前时间戳作为文件名
        except Exception as e:
            tk.messagebox.showerror("错误", f"保存失败：{str(e)}")
            return  
        
        # 将照片显示在控件中
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # 将 BGR 格式的图片转换为 RGB 格式
        pil_image = Image.fromarray(frame)  # 将摄像头帧转换为 PIL 图片格式
        tk_image = ImageTk.PhotoImage(image=pil_image)  # 将 PIL 图片转为 Tkinter 可以显示的图片格式
        self.photo_label.configure(image=tk_image)  # 将标签控件的图片属性设置为新的图片
        self.photo_label.image = tk_image  # 将标签控件的 image 属性设置为新的图片
        print("保存成功")
 
 
class Utils():
    # 获取 13 位的时间戳
    def getCurrentDateLong(self):
        current_timestamp = int(round(time.time() * 1000))  # 获取当前时间的时间戳（精确到毫秒）
        return current_timestamp
 
# 主函数
if __name__ == "__main__":
    app = CameraApp()  # 创建 CameraApp 对象，启动程序