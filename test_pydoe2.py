# 测试pydoe2导入
print("测试pydoe2模块导入...")
try:
    import pydoe2
    print("成功导入pydoe2模块")
    print(f"pydoe2版本: {pydoe2.__version__}")
except ImportError as e:
    print(f"导入失败: {e}")
    import sys
    print(f"Python路径: {sys.path}")