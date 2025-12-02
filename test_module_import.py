# 测试模块导入功能
print("正在测试yuanbao_python_20251105_PFB3xA模块的导入功能...")

# 导入模块
import yuanbao_python_20251105_PFB3xA as pfb_module

print("\n模块导入成功！")
print("模块名称:", pfb_module.__name__)
print("\n模块包含main函数:", hasattr(pfb_module, 'main'))

# 尝试调用main函数（可选）
# pfb_module.main()

print("\n测试完成！")