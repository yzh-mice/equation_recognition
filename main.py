import tkinter as tk
from UI.app import EquationRecognitionApp  # 导入主应用程序类

if __name__ == "__main__":
    root = tk.Tk()
    app = EquationRecognitionApp(root)
    root.mainloop()