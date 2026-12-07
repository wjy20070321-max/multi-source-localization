import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.signal import correlate

# =========================
# 1. 读取Excel数据
# =========================

# 第一种定位方式（4Hz）
data1 = pd.read_excel("data1.xlsx")

# 第二种定位方式（5Hz）
data2 = pd.read_excel("data2.xlsx")

# 提取数据
t1 = data1.iloc[:, 0].values
x1 = data1.iloc[:, 1].values
y1 = data1.iloc[:, 2].values

t2 = data2.iloc[:, 0].values
x2 = data2.iloc[:, 1].values
y2 = data2.iloc[:, 2].values

# =========================
# 2. 插值到统一时间轴
# =========================

# 建立共同时间轴（高频）
t_common = np.arange(
    max(t1.min(), t2.min()),
    min(t1.max(), t2.max()),
    0.01
)

# 三次样条插值
fx1 = interp1d(t1, x1, kind='cubic')
fy1 = interp1d(t1, y1, kind='cubic')

fx2 = interp1d(t2, x2, kind='cubic')
fy2 = interp1d(t2, y2, kind='cubic')

# 插值结果
x1_interp = fx1(t_common)
y1_interp = fy1(t_common)

x2_interp = fx2(t_common)
y2_interp = fy2(t_common)

# =========================
# 3. 利用互相关寻找时间偏差
# =========================

# 使用x方向做相关性分析
corr = correlate(x1_interp, x2_interp, mode='full')

# 最大相关位置
lag = np.argmax(corr) - (len(x2_interp) - 1)

# 时间偏差
dt = lag * 0.01

print("估计时间偏差：", dt, "秒")

# =========================
# 4. 时间校正
# =========================

# 修正第二组时间
t2_corrected = t2 + dt

# 重新插值
fx2_corrected = interp1d(
    t2_corrected,
    x2,
    kind='cubic',
    fill_value="extrapolate"
)

fy2_corrected = interp1d(
    t2_corrected,
    y2,
    kind='cubic',
    fill_value="extrapolate"
)

# =========================
# 5. 构建10Hz轨迹
# =========================

# 10Hz -> 0.1s
t_10hz = np.arange(
    max(t1.min(), t2_corrected.min()),
    min(t1.max(), t2_corrected.max()),
    0.1
)

# 插值
x1_10hz = fx1(t_10hz)
y1_10hz = fy1(t_10hz)

x2_10hz = fx2_corrected(t_10hz)
y2_10hz = fy2_corrected(t_10hz)

# 融合（简单平均）
x_fusion = (x1_10hz + x2_10hz) / 2
y_fusion = (y1_10hz + y2_10hz) / 2

# =========================
# 6. 保存结果
# =========================

result = pd.DataFrame({
    'time': t_10hz,
    'x': x_fusion,
    'y': y_fusion
})

result.to_excel("fusion_result.xlsx", index=False)

print("10Hz轨迹已保存")

# =========================
# 7. 绘图
# =========================

plt.figure(figsize=(8,6))

plt.plot(x1, y1, 'o-', label='方式1')
plt.plot(x2, y2, 's-', label='方式2')

plt.plot(
    x_fusion,
    y_fusion,
    'k',
    linewidth=2,
    label='融合轨迹'
)

plt.xlabel("X/m")
plt.ylabel("Y/m")

plt.legend()
plt.grid()

plt.title("轨迹融合结果")

plt.show()