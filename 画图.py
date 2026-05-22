import matplotlib.pyplot as plt
import numpy as np

# ======================
# 1. 生成三条平行黑线数据
# ======================
x = np.linspace(0, 10, 100)  # X轴范围：0 到 10
slope = 0  # 共同斜率

# 三条平行线（不同截距）
y1 = slope * x + 1.0  # 截距 = 1.0
y2 = slope * x + 3.0  # 截距 = 3.0
y3 = slope * x + 5.0  # 截距 = 5.0

# ======================
# 2. 绘制纯黑平行线（关键设置）
# ======================
plt.figure(figsize=(8, 6))

# 三条线均设为黑色，通过线型区分
plt.plot(x, y1, 'k-', linewidth=2.0)  # 实线
plt.plot(x, y2, 'k-', linewidth=2.0)  # 虚线
plt.plot(x, y3, 'k-', linewidth=2.0) # 点划线

# ======================
# 3. 极简专业设置（无坐标轴/网格/标题）
# ======================
plt.axis('off')  # 完全隐藏坐标轴（符合纯线条需求）
plt.tight_layout(pad=0)  # 消除所有边距

# ======================
# 4. 保存为矢量图（核心！）
# ======================

# plt.show()

plt.savefig(
    "three_black_parallel_lines.svg",  # 输出文件名
    format="svg",                    # 强制矢量格式
    bbox_inches="tight",             # 精确裁剪到线条边界
    pad_inches=0,                    # 零边距（无空白）
    transparent=True                 # 透明背景
)

# 如需PDF格式（学术出版常用）：
# plt.savefig("three_black_parallel_lines.pdf", format="pdf", 
#             bbox_inches="tight", pad_inches=0)

# plt.close()  # 关闭图形避免内存泄漏