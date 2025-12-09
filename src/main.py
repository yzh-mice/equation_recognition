import tkinter as tk
from UI.app import EquationRecognitionApp  

if __name__ == "__main__":
    root = tk.Tk()
    app = EquationRecognitionApp(root)
    root.mainloop()