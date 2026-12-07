import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.interpolate import interp1d
from scipy.signal import correlate
from scipy.signal import savgol_filter

# =====================================
# 1. 读取Excel
# =====================================

data1 = pd.read_excel("data3.xlsx")
data2 = pd.read_excel("data4.xlsx")

# 第一种定位方式
t1 = data1.iloc[:, 0].values
x1 = data1.iloc[:, 1].values
y1 = data1.iloc[:, 2].values

# 第二种定位方式
t2 = data2.iloc[:, 0].values
x2 = data2.iloc[:, 1].values
y2 = data2.iloc[:, 2].values

# =====================================
# 2. 数据滤波（去随机噪声）
# Savitzky-Golay滤波
# =====================================

x1_smooth = savgol_filter(x1, 7, 3)
y1_smooth = savgol_filter(y1, 7, 3)

x2_smooth = savgol_filter(x2, 7, 3)
y2_smooth = savgol_filter(y2, 7, 3)

# =====================================
# 3. 建立统一时间轴
# =====================================

t_common = np.arange(
    max(t1.min(), t2.min()),
    min(t1.max(), t2.max()),
    0.01
)

# =====================================
# 4. 三次样条插值
# =====================================

fx1 = interp1d(t1, x1_smooth, kind='cubic')
fy1 = interp1d(t1, y1_smooth, kind='cubic')

fx2 = interp1d(t2, x2_smooth, kind='cubic')
fy2 = interp1d(t2, y2_smooth, kind='cubic')

# 插值
x1_interp = fx1(t_common)
y1_interp = fy1(t_common)

x2_interp = fx2(t_common)
y2_interp = fy2(t_common)

# =====================================
# 5. 时间偏差估计（互相关）
# =====================================

corr = correlate(x1_interp, x2_interp, mode='full')

lag = np.argmax(corr) - (len(x2_interp) - 1)

dt = lag * 0.01

print("时间偏差 dt =", dt, "秒")

# =====================================
# 6. 时间修正
# =====================================

t2_corrected = t2 + dt

# 重新建立插值函数
fx2_corrected = interp1d(
    t2_corrected,
    x2_smooth,
    kind='cubic',
    fill_value="extrapolate"
)

fy2_corrected = interp1d(
    t2_corrected,
    y2_smooth,
    kind='cubic',
    fill_value="extrapolate"
)

# =====================================
# 7. 重新插值到统一时间轴
# =====================================

x2_aligned = fx2_corrected(t_common)
y2_aligned = fy2_corrected(t_common)

# =====================================
# 8. 系统偏差估计
# =====================================

bx = np.mean(x1_interp - x2_aligned)
by = np.mean(y1_interp - y2_aligned)

print("X方向系统偏差 bx =", bx)
print("Y方向系统偏差 by =", by)

# =====================================
# 9. 系统偏差修正
# =====================================

x2_aligned += bx
y2_aligned += by

# =====================================
# 10. 构建10Hz轨迹
# =====================================

t_10hz = np.arange(
    t_common.min(),
    t_common.max(),
    0.1
)

# 第一组数据
x1_10 = interp1d(
    t_common,
    x1_interp,
    kind='cubic'
)(t_10hz)

y1_10 = interp1d(
    t_common,
    y1_interp,
    kind='cubic'
)(t_10hz)

# 第二组数据
x2_10 = interp1d(
    t_common,
    x2_aligned,
    kind='cubic'
)(t_10hz)

y2_10 = interp1d(
    t_common,
    y2_aligned,
    kind='cubic'
)(t_10hz)

# =====================================
# 11. 卡尔曼融合（简化版）
# =====================================

# 初始化
x_fusion = []
y_fusion = []

# 初始状态
x_est = x1_10[0]
y_est = y1_10[0]

# 初始误差
P = 1

# 过程噪声
Q = 0.01

# 测量噪声
R = 0.1

for i in range(len(t_10hz)):

    # ===== 预测 =====
    P = P + Q

    # ===== 卡尔曼增益 =====
    K = P / (P + R)

    # ===== 融合x =====
    z_x = (x1_10[i] + x2_10[i]) / 2

    x_est = x_est + K * (z_x - x_est)

    # ===== 融合y =====
    z_y = (y1_10[i] + y2_10[i]) / 2

    y_est = y_est + K * (z_y - y_est)

    # ===== 更新误差 =====
    P = (1 - K) * P

    x_fusion.append(x_est)
    y_fusion.append(y_est)

x_fusion = np.array(x_fusion)
y_fusion = np.array(y_fusion)

# =====================================
# 12. 保存结果
# =====================================

result = pd.DataFrame({
    'time(s)': t_10hz,
    'x(m)': x_fusion,
    'y(m)': y_fusion
})

result.to_excel("problem2_result.xlsx", index=False)

print("结果已保存：problem2_result.xlsx")

# =====================================
# 13. 绘图
# =====================================

plt.figure(figsize=(10, 7))

# 原始轨迹
plt.plot(x1, y1, 'o-', alpha=0.5, label='Method 1')

plt.plot(x2, y2, 's-', alpha=0.5, label='Method 2')

# 融合轨迹
plt.plot(
    x_fusion,
    y_fusion,
    'k',
    linewidth=2,
    label='Fused Trajectory'
)

plt.xlabel("X/m")
plt.ylabel("Y/m")

plt.title("Problem 2: Fused Trajectory")

plt.legend()

plt.grid()

plt.show()
