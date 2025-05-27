from sympy import sympify, N

def calculate(expression):
    """
    计算数学表达式的值，支持末尾带等号的表达式
    :param expression: 字符串形式的数学表达式
    :return: 计算结果
    """
    try:
        # 去除末尾等号和空格
        expression = expression.strip()
        if expression.endswith('='):
            expression = expression[:-1].strip()
        # 将字符串解析为符号表达式
        expr = sympify(expression)
        # 计算表达式的值
        result = N(expr)  # 使用 sympy.N() 计算数值
        return result
    except ZeroDivisionError:
        raise ValueError("除零错误")
    except Exception as e:
        raise ValueError(f"表达式错误: {e}")

# 测试用例
if __name__ == "__main__":
    test_expressions = [
        "3 + 5 * (2 - 4) / 2",
        "2 * (3 + 4) / (1 + 1)",
        "-3 + 4 * 2",
        "10 / 0",  # 除零错误
        "1 + + 2",  # 无效表达式
        "3 + 5 * (2 - 4) / 2=",
        "2 * (3 + 4) / (1 + 1)=",
        "-3 + 4 * 2=",
    ]

    for expr in test_expressions:
        try:
            print(f"Expression: {expr}")
            print(f"Result: {calculate(expr)}\n")
        except ValueError as e:
            print(f"Error: {e}\n")