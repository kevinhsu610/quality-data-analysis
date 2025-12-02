# 测试所有模块的导入功能
print("正在测试所有模块的导入功能...")

# 测试PFB3xA模块
print("\n=== 测试 PFB3xA 模块 ===")
try:
    import yuanbao_python_20251105_PFB3xA as pfb_module
    print("✅ PFB3xA模块导入成功")
    print("模块包含main函数:", hasattr(pfb_module, 'main'))
except Exception as e:
    print(f"❌ PFB3xA模块导入失败: {str(e)}")

# 测试PMnBa8模块
print("\n=== 测试 PMnBa8 模块 ===")
try:
    import yuanbao_python_20251105_PMnBa8 as pmn_module
    print("✅ PMnBa8模块导入成功")
    print("模块包含main函数:", hasattr(pmn_module, 'main'))
    print("模块包含MSA_LinearityBias类:", hasattr(pmn_module, 'MSA_LinearityBias'))
except Exception as e:
    print(f"❌ PMnBa8模块导入失败: {str(e)}")

# 测试SDmS7S模块
print("\n=== 测试 SDmS7S 模块 ===")
try:
    import yuanbao_python_20251105_SDmS7S as sdm_module
    print("✅ SDmS7S模块导入成功")
    print("模块包含main函数:", hasattr(sdm_module, 'main'))
    print("模块包含MSA_LinearityBias类:", hasattr(sdm_module, 'MSA_LinearityBias'))
except Exception as e:
    print(f"❌ SDmS7S模块导入失败: {str(e)}")

print("\n=== 所有测试完成 ===")