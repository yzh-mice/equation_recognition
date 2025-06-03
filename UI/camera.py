import time
import cv2
import os
import tkinter as tk
import numpy as np
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageOps

class CameraApp:
    def __init__(self):
        self.window = tk.Tk()
        self.window.title("智能拍摄编辑器")
        self.window.geometry("800x750")

        # 初始化状态
        self.edit_mode = False
        self.original_image = None
        self.edited_image = None
        self.crop_rect = None
        self.scale_ratio = 1.0
        self.image_flipped = False

        # 创建界面组件
        self.create_widgets()
        self.setup_camera()

    def create_widgets(self):
        # 图像显示画布
        self.photo_canvas = tk.Canvas(self.window, width=750, height=550, bg='black')
        self.photo_canvas.pack(pady=5)

        # 控制面板
        control_frame = ttk.Frame(self.window)
        control_frame.pack(pady=5)

        # 拍照按钮
        self.take_btn = ttk.Button(control_frame, text="📸 拍摄", command=self.take_photo)
        self.take_btn.pack(side=tk.LEFT, padx=5)

        # 编辑工具栏
        self.tool_frame = ttk.Frame(control_frame)
        self.edit_btns = {
            'rotate_left': ttk.Button(self.tool_frame, text="↺ 左转90", command=lambda: self.rotate_image(-90)),
            'rotate_right': ttk.Button(self.tool_frame, text="↻ 右转90", command=lambda: self.rotate_image(90)),
            'flip': ttk.Button(self.tool_frame, text="🪞 水平镜像", command=self.flip_image),
            'crop': ttk.Button(self.tool_frame, text="✂️ 裁剪", command=self.start_crop),
            'save': ttk.Button(self.tool_frame, text="💾 保存", command=self.save_image),
            'cancel': ttk.Button(self.tool_frame, text="❌ 取消", command=self.cancel_edit)
        }
        for btn in self.edit_btns.values():
            btn.pack(side=tk.LEFT, padx=2)
        self.tool_frame.pack_forget()

    def setup_camera(self):
        # 初始化摄像头
        self.cap = cv2.VideoCapture(1)
        if not self.cap.isOpened():
            messagebox.showerror("错误", "无法打开摄像头")
            self.window.destroy()
            return

        # 创建保存目录
        self.save_dir = "./history"
        os.makedirs(self.save_dir, exist_ok=True)
        self.update_frame()

    def update_frame(self):
        if not self.edit_mode:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if self.image_flipped:
                    frame = cv2.flip(frame, 1)
                self.show_live_image(frame)
        self.window.after(10, self.update_frame)

    def show_live_image(self, frame):
        pil_image = Image.fromarray(frame)
        w, h = pil_image.size
        ratio = min(750/w, 550/h)
        new_size = (int(w*ratio), int(h*ratio))
        resized = pil_image.resize(new_size, Image.LANCZOS)
        
        self.tk_live_image = ImageTk.PhotoImage(resized)
        self.photo_canvas.delete("all")
        self.photo_canvas.create_image(375, 275, image=self.tk_live_image, anchor=tk.CENTER)

    def take_photo(self):
        ret, frame = self.cap.read()
        if ret:
            self.original_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.edited_image = self.original_image.copy()
            self.enter_edit_mode()
            self.show_edited_image()

    def enter_edit_mode(self):
        self.edit_mode = True
        self.take_btn.config(state=tk.DISABLED)
        self.tool_frame.pack(side=tk.LEFT, padx=5)
        self.photo_canvas.bind("<ButtonPress-1>", self.crop_start)
        self.photo_canvas.bind("<B1-Motion>", self.crop_move)
        self.photo_canvas.bind("<ButtonRelease-1>", self.crop_end)

    def exit_edit_mode(self):
        self.edit_mode = False
        self.take_btn.config(state=tk.NORMAL)
        self.tool_frame.pack_forget()
        self.photo_canvas.unbind("<ButtonPress-1>")
        self.photo_canvas.unbind("<B1-Motion>")
        self.photo_canvas.unbind("<ButtonRelease-1>")
        self.crop_rect = None

    def show_edited_image(self):
        pil_image = Image.fromarray(self.edited_image)
        w, h = pil_image.size
        
        # 计算缩放比例并保存
        self.scale_ratio = min(750/w, 550/h)
        new_size = (int(w*self.scale_ratio), int(h*self.scale_ratio))
        resized = pil_image.resize(new_size, Image.LANCZOS)
        
        self.tk_edit_image = ImageTk.PhotoImage(resized)
        self.photo_canvas.delete("all")
        self.photo_canvas.create_image(375, 275, image=self.tk_edit_image, anchor=tk.CENTER)

    # 图像编辑功能 ----------------------------------
    def rotate_image(self, angle):
        """修复旋转问题：每次直接旋转指定角度"""
        pil_image = Image.fromarray(self.edited_image)
        rotated_image = pil_image.rotate(angle, expand=True)  # 使用expand保持完整图像
        self.edited_image = np.array(rotated_image)
        self.show_edited_image()

    def flip_image(self):
        self.edited_image = cv2.flip(self.edited_image, 1)
        self.show_edited_image()

    def start_crop(self):
        self.crop_rect = None
        self.photo_canvas.delete("rect")

    def crop_start(self, event):
        if self.crop_rect is None:
            # 转换到原始图像坐标
            self.raw_start_x = (event.x - 375 + self.tk_edit_image.width()/2) / self.scale_ratio
            self.raw_start_y = (event.y - 275 + self.tk_edit_image.height()/2) / self.scale_ratio
            
            # 创建裁剪矩形
            self.crop_rect = self.photo_canvas.create_rectangle(
                event.x, event.y, event.x, event.y,
                outline="red", width=2, tags="rect"
            )

    def crop_move(self, event):
        if self.crop_rect:
            self.photo_canvas.coords(
                self.crop_rect,
                self.photo_canvas.coords(self.crop_rect)[0],
                self.photo_canvas.coords(self.crop_rect)[1],
                event.x, event.y
            )

    def crop_end(self, event):
        if self.crop_rect:
            # 保存裁剪坐标
            end_x = (event.x - 375 + self.tk_edit_image.width()/2) / self.scale_ratio
            end_y = (event.y - 275 + self.tk_edit_image.height()/2) / self.scale_ratio
            
            # 边界检查
            x1 = max(0, min(self.raw_start_x, end_x))
            y1 = max(0, min(self.raw_start_y, end_y))
            x2 = min(self.edited_image.shape[1], max(self.raw_start_x, end_x))
            y2 = min(self.edited_image.shape[0], max(self.raw_start_y, end_y))
            
            # 添加确认对话框
            response = messagebox.askyesno("确认裁剪", "是否确认应用裁剪？")
            if response:
                # 执行裁剪
                pil_image = Image.fromarray(self.edited_image)
                self.edited_image = np.array(pil_image.crop((x1, y1, x2, y2)))
                self.show_edited_image()
            else:
                # 取消裁剪，恢复显示
                self.show_edited_image()
            
            self.photo_canvas.delete(self.crop_rect)
            self.crop_rect = None

    def save_image(self):
        if self.edited_image is not None:
            save_path = os.path.join(
                self.save_dir,
                f"camera{Utils.getCurrentDateLong()}.jpg"
            )
            try:
                cv2.imwrite(save_path, cv2.cvtColor(self.edited_image, cv2.COLOR_RGB2BGR))
                messagebox.showinfo("保存成功", f"图片已保存至：\n{save_path}")
                self.exit_edit_mode()
            except Exception as e:
                messagebox.showerror("保存失败", str(e))
            print(str(save_path))
            self.window.destroy()

    def cancel_edit(self):
        self.exit_edit_mode()
        self.edited_image = None

class Utils:
    @staticmethod
    def getCurrentDateLong():
        return int(round(time.time() * 1000))

if __name__ == "__main__":
    app = CameraApp()
    app.window.mainloop()