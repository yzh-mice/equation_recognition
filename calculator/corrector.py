from .calculator import calculate

def grade_equation(equation):
    try:
        parts = equation.split('=', 1)
        if len(parts) != 2:
            return {"is_valid": False, "error": "格式错误"}
        
        expr, user_answer = parts[0].strip(), parts[1].strip()
        
        # 计算正确答案
        correct = calculate(expr)
        
        # 转换用户答案
        try:
            user = float(user_answer) if '.' in user_answer else int(user_answer)
        except ValueError:
            return {"is_valid": False, "error": "无效答案格式"}
        
        # 统一数值类型
        if isinstance(correct, float) and correct.is_integer():
            correct = int(correct)
        if isinstance(user, float) and user.is_integer():
            user = int(user)
        
        return {
            "is_valid": True,
            "is_correct": correct == user,
            "calculated": correct,
            "user_answer": user
        }
    except Exception as e:
        return {"is_valid": False, "error": str(e)}
    
__all__ = ['grade_equation']