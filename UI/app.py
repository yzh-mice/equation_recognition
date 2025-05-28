# -*- coding: utf-8 -*-
import tkinter as tk
from tkinter import scrolledtext, messagebox, filedialog
from tensorflow.keras.models import load_model
from pathlib import Path
import os
import subprocess
import threading
import sys
from PIL import Image, ImageTk

# 导入核心模块
from image_processing.detector import detect_characters
from image_processing.image_processor import preprocess_image, load_image
from image_processing.char_processor import process_and_save_chars, recognize_equation
from calculator.calculator import calculate
from calculator.corrector import grade_equation  # 新增批改模块

class ModeWindow(tk.Toplevel):
    """模式选择子窗口"""
    def __init__(self, master, mode, process_callback):
        super().__init__(master)
        self.mode = mode
        self.process_callback = process_callback
        self.title(f"{mode}模式" if mode == "计算" else f"{mode}模式")
        self.geometry("300x200")
        self._create_widgets()

    def _create_widgets(self):
        """创建子窗口组件"""
        tk.Label(self, text=f"请选择操作方式", font=("Arial", 12)).pack(pady=10)

        # 选择图片按钮
        select_btn = tk.Button(
            self,
            text="选择已有照片",
            command=self._handle_file_select,
            width=15,
            height=2
        )
        select_btn.pack(pady=5)

        # 拍照按钮
        camera_btn = tk.Button(
            self,
            text="拍照识别",
            command=self._handle_camera,
            width=15,
            height=2
        )
        camera_btn.pack(pady=5)

    def _handle_file_select(self):
        """处理文件选择"""
        file_path = filedialog.askopenfilename(
            filetypes=[("图片文件", "*.jpg *.jpeg *.png")]
        )
        if file_path:
            self.destroy()
            self.process_callback(file_path, self.mode, use_camera=False)

    def _handle_camera(self):
        """处理拍照操作"""
        self.destroy()
        self.process_callback(None, self.mode, use_camera=True) 

class EquationRecognitionApp:
    def __init__(self, master):
        self.master = master
        master.title("智能算式处理系统")
        master.geometry("800x600")
        
        # 初始化配置
        self.current_dir = os.path.dirname(os.path.abspath(__file__))
        self.camera_script = os.path.join(self.current_dir, "camera.py")
        BASE_DIR = Path(__file__).parent.parent.absolute()  # 获取项目根目录
        self.model = load_model("my_model.keras")

        
        # 创建界面组件
        self._create_widgets()
        
        # 状态变量
        self.is_processing = False

    def _create_widgets(self):
        """创建主界面组件"""
        # 标题
        tk.Label(self.master, text="智能算式处理系统", 
                font=("微软雅黑", 18, "bold")).pack(pady=20)

        # 模式选择按钮区
        mode_frame = tk.Frame(self.master)
        mode_frame.pack(pady=30)

        # 计算模式按钮
        calc_btn = tk.Button(
            mode_frame,
            text="计算模式",
            command=lambda: self._show_mode_window("计算"),
            width=20,
            height=3,
            bg="#EE0000",
            fg="white"
        )
        calc_btn.pack(side=tk.LEFT, padx=20)

        # 批改模式按钮
        grade_btn = tk.Button(
            mode_frame,
            text="批改模式",
            command=lambda: self._show_mode_window("批改"),
            width=20,
            height=3,
            bg="#66CCFF",
            fg="white"
        )
        grade_btn.pack(side=tk.LEFT, padx=20)

        # 图片显示区
        self.image_frame = tk.LabelFrame(self.master, text="图片预览", 
                                      font=("Arial", 10))
        self.image_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        self.image_label = tk.Label(self.image_frame)
        self.image_label.pack()

        # 输出信息区
        output_frame = tk.LabelFrame(self.master, text="处理结果", 
                                   font=("Arial", 10))
        output_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        self.output_area = scrolledtext.ScrolledText(
            output_frame,
            wrap=tk.WORD,
            state='disabled',
            font=('Consolas', 10),
            height=10
        )
        self.output_area.pack(fill=tk.BOTH, expand=True)

        # 状态栏
        self.status_var = tk.StringVar()
        self.status_var.set("就绪")
        tk.Label(self.master, textvariable=self.status_var,
                bd=1, relief=tk.SUNKEN, anchor=tk.W).pack(fill=tk.X, padx=10)

    def _show_mode_window(self, mode):
        """显示模式选择子窗口"""
        if self.is_processing:
            messagebox.showwarning("警告", "当前有任务正在处理！")
            return
        
        ModeWindow(self.master, mode, self._process_image)

    def _process_image(self, img_path, mode, use_camera=False):
        self._clear_output() 
        print(f"[Debug] 模式: {mode}, 使用摄像头: {use_camera}, 路径: {img_path}")
        """统一处理图片的核心方法"""
        try:
            if use_camera:
                img_path = self._capture_image(camera_script=self.camera_script)
                if not img_path:
                    raise ValueError("拍照未完成")
            self._show_image(img_path)
            equations = self._recognize_equations(img_path)

            results = []
            for idx, eq in enumerate(equations, 1):
                try:
                    if mode == "计算":
                        result = f"{eq} \nresult: {calculate(eq)}"
                    elif mode == "批改":
                        grade_result = grade_equation(eq)
                        if grade_result["is_valid"]:
                            status = "✓ 正确" if grade_result["is_correct"] else "✗ 错误"
                            result = (
                                f"{eq}\n状态: {status}\n"
                                f"正确答案: {grade_result['calculated']}\n"
                                f"提交答案: {grade_result['user_answer']}\n"
                            )
                        else:
                            result = f"{eq}\n错误: {grade_result['error']}\n"
                    results.append(f"第{idx}个算式：\n{result}")
                except Exception as e:
                    results.append(f"第{idx}个算式：\n{eq}\n处理错误: {str(e)}\n")

            output = "\n".join(results)
            self._append_output(output)
            self.status_var.set("处理完成")

        except Exception as e:
            self._append_output(f"处理错误: {str(e)}\n")
            self.status_var.set(f"错误: {str(e)}")

    def _capture_image(self, camera_script="camera.py"):
        """调用摄像头拍照并返回路径"""
        try:
            # 通过子进程调用camera.py并捕获输出
            result = subprocess.run(
                [sys.executable, camera_script],
                capture_output=True,
                text=True,
                timeout=60
            )
            
            if result.returncode == 0:
                # 解析最后一行输出（保存路径）
                output_lines = result.stdout.strip().split('\n')
                return output_lines[-1] if output_lines else None
            else:
                self._append_output(f"拍照失败: {result.stderr}\n")
                return None
                
        except subprocess.TimeoutExpired:
            self._append_output("拍照超时，请检查摄像头权限\n")
            return None

    def _recognize_equations(self, img_path):
        """识别图片中的算式"""
        try:
            image = load_image(img_path)
            processed = preprocess_image(image)
            grouped = detect_characters(processed)
            
            equations = []
            for row in grouped:
                for expr_boxes in row:
                    saved_chars = process_and_save_chars(processed, expr_boxes)
                    equation = recognize_equation(self.model, saved_chars)
                    equations.append(equation+" ")
            return equations
        except Exception as e:
            raise RuntimeError(f"识别失败: {str(e)}")

    def _show_image(self, img_path):
        """显示图片"""
        try:
            img = Image.open(img_path)
            img.thumbnail((300,200))
            photo = ImageTk.PhotoImage(img)
            self.image_label.config(image=photo)
            self.image_label.image = photo
        except Exception as e:
            self._append_output(f"图片显示错误: {str(e)}\n")

    def _append_output(self, text):
        """添加输出信息"""
        self.output_area.configure(state='normal')
        self.output_area.insert(tk.END, text)
        self.output_area.see(tk.END)
        self.output_area.configure(state='disabled')
        self.master.update()

    def _clear_output(self):
        """清空输出区"""
        self.output_area.configure(state='normal')
        self.output_area.delete(1.0, tk.END)
        self.output_area.configure(state='disabled')

if __name__ == "__main__":
    root = tk.Tk()
    app = EquationRecognitionApp(root)
    root.mainloop()