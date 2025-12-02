import sys
import inspect

# 尝试导入msa_linearity_bias模块
try:
    import msa_linearity_bias
    print("成功导入msa_linearity_bias模块")
    
    # 检查模块属性
    print("\n模块属性:")
    print(f"模块名称: {msa_linearity_bias.__name__}")
    
    # 检查show_doe_ui函数是否存在
    if hasattr(msa_linearity_bias, 'show_doe_ui'):
        print("\n✅ show_doe_ui()函数存在")
        show_ui_func = getattr(msa_linearity_bias, 'show_doe_ui')
        
        # 检查是否是函数
        if inspect.isfunction(show_ui_func):
            print(f"函数签名: {inspect.signature(show_ui_func)}")
            print(f"函数文档: {show_ui_func.__doc__}")
            print("\n✓ show_doe_ui()函数已正确实现并可调用")
        else:
            print("❌ show_doe_ui存在但不是函数")
    else:
        print("\n❌ show_doe_ui()函数不存在")
        print("模块中可用的属性:")
        for attr in dir(msa_linearity_bias):
            if not attr.startswith('_'):
                print(f"  - {attr}")
                
except ImportError as e:
    print(f"导入失败: {e}")
except Exception as e:
    print(f"发生错误: {e}")

print("\n测试完成")