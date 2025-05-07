import tkinter as tk
from tkinter import scrolledtext, messagebox
import os
import subprocess
import threading
import sys
 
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
        #标题
        title_label = tk.Label(self.master, text="算式识别系统", font=("Arial", 16))
        title_label.pack(pady=10)
        
        #主面板
        main_frame = tk.Frame(self.master)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        #功能按钮区
        button_frame = tk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        #拍摄按钮
        train_btn = tk.Button(
            button_frame, 
            text="拍摄", 
            command=self.start_training,
            width=15,
            height=2
        )
        train_btn.pack(side=tk.LEFT, padx=10)
        
        #测试按钮
        test_btn = tk.Button(
            button_frame, 
            text="测试", 
            command=self.start_testing,
            width=15,
            height=2
        )
        test_btn.pack(side=tk.LEFT, padx=10)
        
        #停止按钮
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
        
        #输出显示区
        output_frame = tk.LabelFrame(main_frame, text="运行输出", padx=10, pady=10)
        output_frame.pack(fill=tk.BOTH, expand=True)
        
        self.output_area = scrolledtext.ScrolledText(
            output_frame,
            wrap=tk.WORD,
            state='disabled',
            font=('Consolas', 10) 
        )
        self.output_area.pack(fill=tk.BOTH, expand=True)
        
        #状态栏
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