# -*- coding: utf-8 -*-
import tkinter as tk
from tkinter import scrolledtext, messagebox, filedialog, ttk
from tensorflow.keras.models import load_model
from pathlib import Path
import os
import subprocess
import threading
import sys
from PIL import Image, ImageTk
import glob
import re
import numpy as np

# 导入核心模块
from image_processing.detector import detect_characters
from image_processing.image_processor import preprocess_image, load_image
from image_processing.char_processor import process_and_save_chars, recognize_equation
from calculator.calculator import calculate
from calculator.corrector import grade_equation  
from calculator.solver import solve_equation, solve_equation_system  

# 19类
class_names_list_19 = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    ')', '(', '/', '*', '+', '-', '=', 'y', 'z'
]
# 17类（不含y、z）
class_names_list_17 = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    ')', '(', '/', '*', '+', '-', '='
]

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


class PhotoManagementWindow(tk.Toplevel):
    def __init__(self, master, photo_directory, process_callback):
        super().__init__(master)
        self.title("照片管理")
        self.geometry("800x600")
        self.photo_directory = photo_directory
        self.master = master  # 保存主窗口引用
        self.process_callback = process_callback  # 保存处理回调函数

        # 存放照片缩略图的容器
        self.images = []
        self.selected_image_path = None

        # 操作按钮
        btn_frame = tk.Frame(self)
        btn_frame.pack(fill=tk.X, pady=5)

        load_btn = tk.Button(btn_frame, text="刷新图片", command=self.load_images)
        load_btn.pack(side=tk.LEFT, padx=5)

        delete_btn = tk.Button(btn_frame, text="删除选中图片", command=self.delete_selected_image)
        delete_btn.pack(side=tk.LEFT, padx=5)

        culculate_btn = tk.Button(btn_frame, text="计算所选图片", command=self.culculate_selected_image)
        culculate_btn.pack(side=tk.LEFT, padx=5)

        correct_btn = tk.Button(btn_frame, text="批改所选图片", command=self.corect_selected_image)
        correct_btn.pack(side=tk.LEFT, padx=5)

        # 滚动区域显示图片
        self.canvas = tk.Canvas(self)
        self.scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.scrollable_frame = ttk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(
                scrollregion=self.canvas.bbox("all")
            )
        )

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.load_images()

    def load_images(self):
        # 清空之前的内容
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        self.images.clear()

        # 获取图片文件，按创建时间排序（最新在后）
        image_files = glob.glob(os.path.join(self.photo_directory, "*.*"))
        image_files.sort(key=os.path.getmtime, reverse=True)
        # 过滤支持的图片格式
        supported_formats = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
        image_files = [f for f in image_files if os.path.splitext(f)[1].lower() in supported_formats]

        # 按文件修改时间排序
        image_files.sort(key=os.path.getmtime, reverse=True)

        # 生成缩略图显示
        for idx, image_path in enumerate(image_files):
            try:
                img = Image.open(image_path)
                img.thumbnail((120, 120))
                imgtk = ImageTk.PhotoImage(img)
                label = tk.Label(self.scrollable_frame, image=imgtk, relief=tk.RAISED)
                label.image = imgtk  # 保持引用
                label.grid(row=idx//5, column=idx%5, padx=5, pady=5)

                # 绑定点击事件
                label.bind("<Button-1>", lambda e, path=image_path: self.select_image(path, e.widget))
                # 标记鼠标选中的图片
                label.bind("<Double-Button-1>", lambda e, path=image_path: self.open_image_detail(path))
                
                # 保存到图片列表
                self.images.append((image_path, label))
            except Exception as e:
                print(f"加载图片失败 {image_path}: {e}")

    def select_image(self, image_path, widget):
        # 清除之前的选择
        for _, lbl in self.images:
            lbl.config(relief=tk.RAISED)
        # 设置当前选中
        widget.config(relief=tk.SOLID)
        self.selected_image_path = image_path

    def delete_selected_image(self):
        if self.selected_image_path and os.path.exists(self.selected_image_path):
            confirm = messagebox.askyesno("确认删除", "确定要删除选中的图片吗？")
            if confirm:
                try:
                    os.remove(self.selected_image_path)
                    self.load_images()
                    self.selected_image_path = None
                    messagebox.showinfo("删除成功", "图片已删除")
                except Exception as e:
                    messagebox.showerror("错误", f"删除图片失败: {e}")
        else:
            messagebox.showwarning("未选择图片", "请先选择一张图片进行删除。")

    def culculate_selected_image(self):
        if not self.selected_image_path:
            messagebox.showwarning("未选择图片", "请先选择一张图片进行计算。")
            return
        
        try:
            # 调用主应用的识别方法
            self.process_callback(self.selected_image_path, "计算", use_camera=False)
            self.destroy()  # 关闭管理窗口
        except FileNotFoundError:
            messagebox.showerror("错误", "图片文件不存在，请重新选择。")
        except Exception as e:
            messagebox.showerror("错误", f"计算图片失败: {e}")

    def corect_selected_image(self):
        if not self.selected_image_path:
            messagebox.showwarning("未选择图片", "请先选择一张图片进行批改。")
            return
        
        try:
            # 调用主应用的识别方法
            self.process_callback(self.selected_image_path, "批改", use_camera=False)
            self.destroy()  # 关闭管理窗口
        except FileNotFoundError:
            messagebox.showerror("错误", "图片文件不存在，请重新选择。")
        except Exception as e:
            messagebox.showerror("错误", f"批改图片失败: {e}")

    def open_image_detail(self, image_path):
        # 双击可以打开大图
        top = tk.Toplevel(self)
        top.title("图片详情")
        try:
            img = Image.open(image_path)
            img = img.resize((600, 600), resample=Image.LANCZOS)
            imgtk = ImageTk.PhotoImage(img)
            label = tk.Label(top, image=imgtk)
            label.image = imgtk
            label.pack()
        except Exception as e:
            messagebox.showerror("错误", f"无法打开图片: {e}") 

class EquationRecognitionApp:
    def __init__(self, master):
        self.master = master
        master.title("智能算式处理系统")
        master.geometry("800x600")
        
        # 初始化配置
        self.current_dir = os.path.dirname(os.path.abspath(__file__))
        self.camera_script = os.path.join(self.current_dir, "camera.py")
        BASE_DIR = Path(__file__).parent.parent.absolute()  # 获取项目根目录

        # 加载两个模型
        self.model_equation = load_model("my_model\\my_model.keras")                # 方程模式
        self.model_pattern = load_model("my_model\\my_model_no_17_18.keras")        # 计算/批改模式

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

        # 方程模式按钮
        equation_btn = tk.Button(
            mode_frame,
            text="方程模式",
            command=lambda: self._show_mode_window("方程"),
            width=20,
            height=3,
            bg="#99CC00",
            fg="white"
        )
        equation_btn.pack(side=tk.LEFT, padx=20)

        # 拍摄历史
        photo_mgmt_btn = tk.Button(
        mode_frame,
        text="拍摄历史",
        command=self._photo_management,
        width=20,
        height=3,
        bg="#00FFCC", 
        fg="white"
        )
        photo_mgmt_btn.pack(side=tk.LEFT, padx=20)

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
        
    def _photo_management(self):
        """打开照片管理窗口"""
        if self.is_processing:
            messagebox.showwarning("警告", "当前有任务正在处理！")
            return
        photo_dir = "./history"
        if not os.path.exists(photo_dir):
            raise(FileNotFoundError(f"照片目录不存在: {photo_dir}"))
            return 1
        PhotoManagementWindow(self.master, photo_dir, self._process_image)
        

    def _show_mode_window(self, mode):
        """显示模式选择子窗口"""
        if self.is_processing:
            messagebox.showwarning("警告", "当前有任务正在处理！")
            return
        
        ModeWindow(self.master, mode, self._process_image)

    def _process_image(self, img_path, mode, use_camera=False):
        self._clear_output() 
        try:
            if use_camera:
                img_path = self._capture_image(camera_script=self.camera_script)
                if not img_path:
                    raise ValueError("拍照未完成")
            self._show_image(img_path)
            equations = self._recognize_equations(img_path, mode)

            if mode == "方程":
                # 仅用于显示，把*替换为x
                display_equations = [eq.replace('*', 'x') for eq in equations]
                self._append_output(f"识别到的方程：\n" + "\n".join(display_equations) + "\n")
                if len(equations) > 1:
                    solution = solve_equation_system(equations)
                    result = f"解: {solution}\n"
                else:
                    solution = solve_equation(equations[0])
                    result = f"解: {solution}\n"
                self._append_output(result)
            else:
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
                        results.append(result)
                    except Exception as e:
                        results.append(f"{eq}\n处理错误: {str(e)}\n")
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

    def _recognize_equations(self, img_path, mode):
        """识别图片中的算式"""
        try:
            image = load_image(img_path)
            processed = preprocess_image(image)
            grouped = detect_characters(processed)
            
            # 根据模式选择模型
            if mode == "方程":
                model = self.model_equation
                class_names = class_names_list_19
            else:
                model = self.model_pattern
                class_names = class_names_list_17

            equations = []
            for row in grouped:
                for expr_boxes in row:
                    if len(expr_boxes) <= 1:
                        continue
                    saved_chars = process_and_save_chars(processed, expr_boxes)
                    equation = recognize_equation(model, saved_chars, mode, class_names)
                    equation = postprocess_equation(equation, mode)
                    equations.append(equation + " ")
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

def postprocess_equation(equation: str, mode: str = None) -> str:
    # 先修正数字夹着的括号
    equation = re.sub(r'(\d)\(', r'\g<1>1', equation)
    equation = re.sub(r'\)(\d)', r'1\g<1>', equation)

    # 批改模式下，若没有等号，将最后一个除号替换为等号
    if mode == "批改" and '=' not in equation:
        pos = equation.rfind('/')
        if pos != -1:
            equation = equation[:pos] + '=' + equation[pos+1:]

    # 统计左右括号数量
    left_count = equation.count('(')
    right_count = equation.count(')')

    # 若有z无等号，则将最后一个z替换为等号
    pos = equation.rfind('z')
    if pos != -1 and equation.rfind('=') == -1:
        equation = equation[:pos] + '=' + equation[pos+1:]

    # 如果左右括号数量相等，直接返回
    if left_count == right_count:
        return equation

    # 括号数量不等时，替换多余的括号为1
    if left_count > right_count:
        diff = left_count - right_count
        equation, n = re.subn(r'(\d)\(', r'\g<1>1', equation, count=diff)
        if n < diff:
            equation = equation.replace('(', '1', diff - n)
    elif right_count > left_count:
        diff = right_count - left_count
        equation, n = re.subn(r'\)(\d)', r'1\g<1>', equation, count=diff)
        if n < diff:
            equation = equation.replace(')', '1', diff - n)
    return equation

if __name__ == "__main__":
    root = tk.Tk()
    app = EquationRecognitionApp(root)
    root.mainloop()