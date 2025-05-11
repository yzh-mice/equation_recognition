import tkinter as tk
from tkinter import scrolledtext, messagebox, filedialog
import os
import subprocess
import threading
import sys
import cv2
import numpy as np
from keras.models import load_model
from PIL import Image, ImageTk

# 导入拆分后的模块
from image_processing.detector import detect_characters
from image_processing.visualize import visualize_results
from image_processing.image_processor import preprocess_image, load_image
from image_processing.char_processor import process_and_save_chars, recognize_equation
from calculator.calculator import calculate
 
class EquationRecognitionApp:
    def __init__(self, master):
        self.master = master
        master.title("算式识别系统")
        master.geometry("800x600")
        
        #设置路径，后续记得添加
        self.current_dir = os.path.dirname(os.path.abspath(__file__))
        self.camera_script = os.path.join(self.current_dir, "camera.py")
        self.test_script = os.path.join(self.current_dir, "test.py")
        
        #创建UI界面
        self.create_widgets()
        
        #存储运行状态
        self.is_running = False
        self.process = None

    def create_widgets(self):
        """创建界面组件"""
        # 标题
        title_label = tk.Label(self.master, text="算式识别系统", font=("Arial", 16))
        title_label.pack(pady=10)

        # 主面板
        main_frame = tk.Frame(self.master)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        # 功能按钮区
        button_frame = tk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)

        # 拍摄按钮
        train_btn = tk.Button(
            button_frame, 
            text="拍摄", 
            command=self.start_training,
            width=15,
            height=2
        )
        train_btn.pack(side=tk.LEFT, padx=10)

        # 新增“选择图片识别”按钮
        recognize_btn = tk.Button(
            button_frame,
            text="选择图片识别",
            command=self.recognize_from_file,
            width=15,
            height=2
        )
        recognize_btn.pack(side=tk.LEFT, padx=10)

        # 停止按钮
        stop_btn = tk.Button(
            button_frame, 
            text="停止", 
            command=self.stop_script,
            width=15,
            height=2,
            state=tk.DISABLED
        )
        stop_btn.pack(side=tk.RIGHT, padx=10)
        self.stop_btn = stop_btn

        # 图片显示区
        image_frame = tk.LabelFrame(main_frame, text="选取的图片", padx=10, pady=10)
        image_frame.pack(fill=tk.BOTH, expand=True)

        self.image_label = tk.Label(image_frame)  # 用于显示图片的标签
        self.image_label.pack()

        # 输出显示区
        output_frame = tk.LabelFrame(main_frame, text="运行输出", padx=10, pady=10)
        output_frame.pack(fill=tk.BOTH, expand=True)

        self.output_area = scrolledtext.ScrolledText(
            output_frame,
            wrap=tk.WORD,
            state='disabled',
            font=('Consolas', 10) 
        )
        self.output_area.pack(fill=tk.BOTH, expand=True)

        # 状态栏
        self.status_var = tk.StringVar()
        self.status_var.set("就绪")
        status_bar = tk.Label(
            self.master, 
            textvariable=self.status_var, 
            bd=1, 
            relief=tk.SUNKEN, 
            anchor=tk.W
        )
        status_bar.pack(fill=tk.X, padx=10, pady=5)

    def start_training(self):
        """启动拍摄"""
        if self.is_running:
            messagebox.showwarning("警告", "当前有任务正在运行！")
            return
            
        if not os.path.exists(self.camera_script):
            messagebox.showerror("错误", f"找不到模型脚本: {self.camera_script}")
            return
            
        self.clear_output()
        self.append_output("=== 正在调用摄像头（未完成） ===\n")
        self.run_script(self.camera_script, "camera")

    def start_testing(self):
        """启动测试"""
        if self.is_running:
            messagebox.showwarning("警告", "当前有任务正在运行！")
            return
            
        if not os.path.exists(self.test_script):
            messagebox.showerror("错误", f"找不到测试脚本: {self.test_script}")
            return
            
        self.clear_output()
        self.append_output("=== 开始测试 ===\n")
        self.run_script(self.test_script, "test")

    def recognize_from_file(self):
        """从文件中选择图片并进行识别"""
        # 打开文件选择对话框
        file_path = filedialog.askopenfilename(
            title="选择图片文件",
            filetypes=[("图片文件", "*.jpg;*.jpeg;*.png"), ("所有文件", "*.*")]
        )
        if not file_path:
            return  # 用户取消选择

        self.clear_output()
        self.append_output(f"=== 正在识别图片: {file_path} ===\n")

        try:
            # 显示选取的图片
            image = Image.open(file_path)
            image = image.resize((200, 150), Image.Resampling.LANCZOS)  # 调整图片大小
            photo = ImageTk.PhotoImage(image)
            self.image_label.configure(image=photo)
            self.image_label.image = photo  # 保存引用，防止被垃圾回收

            # 1. 加载模型
            model = load_model('my_model')
            # 2. 加载图片
            image = load_image(file_path)
            if image is None:
                raise ValueError("无法加载图片，请检查文件格式")

            # 3. 预处理图片
            processed_image = preprocess_image(image)

            # 4. 字符检测并分组
            grouped_expressions = detect_characters(processed_image)

            # 5. 处理每个等式
            for row_idx, row in enumerate(grouped_expressions):
                for expr_idx, expr_boxes in enumerate(row):
                    self.append_output(f"  Expression {expr_idx + 1}:")

                    # 提取字符图像
                    saved_chars = process_and_save_chars(processed_image, expr_boxes)

                    # 识别等式
                    equation = recognize_equation(model, saved_chars)
                    self.append_output(f"   {equation}\n")

                    # 计算结果
                    try:
                        result = calculate(equation)
                        self.append_output(f"    Calculated Result: {result}\n")
                    except ValueError as calc_error:
                        self.append_output(f"    Calculation Error: {calc_error}\n")

            self.status_var.set("识别完成")

        except Exception as e:
            self.append_output(f"识别失败: {str(e)}\n")
            self.status_var.set(f"错误: {str(e)}")

    def run_script(self, script_path, script_type):
        """运行指定脚本"""
        self.is_running = True
        self.stop_btn.config(state=tk.NORMAL)
        self.status_var.set(f"正在运行{script_type}...")
        
        # 在新线程中运行脚本
        thread = threading.Thread(
            target=self._execute_script,
            args=(script_path, script_type),
            daemon=True
        )
        thread.start()

    def _execute_script(self, script_path, script_type):
        """执行脚本并捕获输出"""
        try:
            self.process = subprocess.Popen(
                [sys.executable, script_path],
                cwd=os.path.dirname(script_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                universal_newlines=True,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
            )
            
            # 实时读取输出
            while True:
                output = self.process.stdout.readline()
                if output == '' and self.process.poll() is not None:
                    break
                if output:
                    self.append_output(output)
            
            return_code = self.process.poll()
            if return_code == 0:
                self.append_output(f"\n=== {script_type}完成 ===\n")
                self.status_var.set(f"{script_type}完成")
            else:
                self.append_output(f"\n=== {script_type}失败 (代码: {return_code}) ===\n")
                self.status_var.set(f"{script_type}失败 (代码: {return_code})")
                
        except Exception as e:
            self.append_output(f"\n错误: {str(e)}\n")
            self.status_var.set(f"错误: {str(e)}")
            
        finally:
            self.is_running = False
            self.process = None
            self.master.after(0, lambda: self.stop_btn.config(state=tk.DISABLED))

    def stop_script(self):
        """停止当前运行的脚本"""
        if self.process and self.is_running:
            try:
                self.process.terminate()
                self.append_output("\n=== 已发送停止信号 ===\n")
                self.status_var.set("已停止")
            except Exception as e:
                self.append_output(f"\n停止失败: {str(e)}\n")
                self.status_var.set(f"停止错误: {str(e)}")
            finally:
                self.is_running = False
                self.process = None
                self.stop_btn.config(state=tk.DISABLED)

    def append_output(self, text):
        """向输出区域添加文本"""
        self.output_area.configure(state='normal')
        self.output_area.insert(tk.END, text)
        self.output_area.see(tk.END)  # 自动滚动到底部
        self.output_area.configure(state='disabled')
        self.master.update()  # 实时更新UI

    def clear_output(self):
        """清空输出区域"""
        self.output_area.configure(state='normal')
        self.output_area.delete(1.0, tk.END)
        self.output_area.configure(state='disabled')

if __name__ == "__main__":
    root = tk.Tk()
    app = EquationRecognitionApp(root)
    root.mainloop()