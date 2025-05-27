from .calculator import calculate

def grade_equation(equation):
    try:
        parts = equation.split('=', 1)
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            return {"is_valid": False, "error": "格式错误"}

        expr, user_answer = parts[0].strip(), parts[1].strip()
        correct = calculate(expr)

        try:
            user = float(user_answer)
            correct_f = float(correct)
            is_correct = abs(correct_f - user) < 1e-6
        except ValueError:
            return {"is_valid": False, "error": "无效答案格式"}

        # 显示时尽量用整型
        if float(correct).is_integer():
            correct = int(correct)
        if float(user).is_integer():
            user = int(user)

        return {
            "is_valid": True,
            "is_correct": is_correct,
            "calculated": correct,
            "user_answer": user
        }
    except Exception as e:
        return {"is_valid": False, "error": str(e)}

__all__ = ['grade_equation']