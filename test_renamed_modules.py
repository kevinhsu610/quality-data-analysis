#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试重命名后的模块导入和功能
"""

import sys
import os

def test_module_import(module_name, expected_class=None, has_main=True):
    """测试模块导入和检查关键组件"""
    print(f"\n=== 测试 {module_name} 模块 ===")
    try:
        # 动态导入模块
        module = __import__(module_name)
        print(f"✅ 成功导入 {module_name} 模块")
        
        # 检查main函数
        if has_main:
            if hasattr(module, 'main'):
                print(f"✅ 模块包含main函数")
            else:
                print(f"❌ 模块缺少main函数")
        
        # 检查特定类
        if expected_class:
            if hasattr(module, expected_class):
                print(f"✅ 模块包含 {expected_class} 类")
            else:
                print(f"❌ 模块缺少 {expected_class} 类")
                
        return True
    except ImportError as e:
        print(f"❌ 导入失败: {str(e)}")
        return False
    except Exception as e:
        print(f"❌ 测试过程中出错: {str(e)}")
        return False

def main():
    """主测试函数"""
    print("开始测试重命名后的模块...\n")
    
    # 测试各个模块
    results = []
    
    # 1. DOE设计工具模块
    results.append(test_module_import('doe_design_tool', has_main=True))
    
    # 2. MSA线性与偏倚分析模块
    results.append(test_module_import('msa_linearity_bias', expected_class='MSA_LinearityBias', has_main=True))
    
    # 3. Streamlit版MSA分析模块
    results.append(test_module_import('msa_streamlit_app', expected_class='MSA_LinearityBias', has_main=True))
    
    # 总结
    print("\n=== 测试总结 ===")
    success_count = sum(results)
    total_count = len(results)
    
    print(f"成功: {success_count}/{total_count}")
    
    if success_count == total_count:
        print("🎉 所有模块测试通过！")
    else:
        print("⚠️ 部分模块测试失败，请检查")

if __name__ == "__main__":
    main()