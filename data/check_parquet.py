import pyarrow.parquet as pq
import sys

file_path = sys.argv[1]

try:
    # 尝试只读取文件的元数据/结构，这是最快的验证方式
    pq.ParquetFile(file_path)
    print(f"✅ 文件 '{file_path}' 是一个有效的 Parquet 文件。")
except Exception as e:
    print(f"❌ 文件 '{file_path}' 读取失败，文件已损坏或格式错误。")
    print("错误信息:", e)