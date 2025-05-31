import re
from sympy import symbols, Eq, solve, sympify

def preprocess_equation(eq_str):
    # 替换 * 为 x，统一变量为小写，去除空格
    eq_str = eq_str.replace('*', 'x').replace('X', 'x').replace('Y', 'y').replace('Z', 'z').replace(' ', '')
    # 用正则在数字和字母之间加乘号
    eq_str = re.sub(r'(\d)([a-z])', r'\1*\2', eq_str)
    eq_str = re.sub(r'([a-z])(\d)', r'\1*\2', eq_str)
    return eq_str

def solve_equation(equation_str):
    equation_str = preprocess_equation(equation_str)
    x, y, z = symbols('x y z')
    if '=' not in equation_str:
        return "不是有效的方程"
    left, right = equation_str.split('=', 1)
    try:
        eq = Eq(sympify(left), sympify(right))
        vars_in_eq = [v for v in (x, y, z) if v in eq.free_symbols]
        if not vars_in_eq:
            return "没有未知数"
        result = solve(eq, vars_in_eq)
        return result
    except Exception as e:
        return f"解析错误: {e}"

def solve_equation_system(equations):
    x, y, z = symbols('x y z')
    eqs = []
    for eq_str in equations:
        eq_str = preprocess_equation(eq_str)
        if '=' not in eq_str:
            continue
        left, right = eq_str.split('=', 1)
        try:
            eqs.append(Eq(sympify(left), sympify(right)))
        except Exception as e:
            return f"解析错误: {eq_str} -> {e}"
    if not eqs:
        return "没有有效的方程"
    vars_in_eq = set().union(*(eq.free_symbols for eq in eqs))
    try:
        result = solve(eqs, vars_in_eq)
        return result
    except Exception as e:
        return f"解析错误: {e}"