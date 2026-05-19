#!/usr/bin/env python3
"""诊断脚本"""
import sys, os
print(f"Python: {sys.executable}")
print(f"CWD: {os.getcwd()}")
print(f"sys.path[0]: {sys.path[0]}")

# Test numpy/pandas
try:
    sys.path.insert(0, 'D:/Apps/Python')
    print(f"After insert: sys.path[:3] = {sys.path[:3]}")
    import numpy as np
    print(f"numpy: {np.__version__}")
    import pandas as pd
    print(f"pandas: {pd.__version__}")
    print("All imports OK!")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
