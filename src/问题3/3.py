import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.interpolate import interp1d
from scipy.signal import correlate
from scipy.signal import savgol_filter
from scipy.stats import ttest_1samp

# =====================================
# 1. 读取数据
# =====================================

data1 = pd.read_excel("data5.xlsx")
data2 = pd.read_excel("data6.xlsx")

t1 = data1.iloc[:, 0].values
x1 = data1.iloc[:, 1].values
y1 = data1.iloc[:, 2].values

t2 = data2.iloc[:, 0].values
x2 = data2.iloc[:, 1].values
y2 = data2.iloc[:, 2].values

# =====================================
# 2. 滤波去噪
# =====================================

x1 = savgol_filter(x1, 7, 3)
y1 = savgol_filter(y1, 7, 3)

x2 = savgol_filter(x2, 7, 3)
y2 = savgol_filter(y2, 7, 3)

# =====================================
# 3. 建立统一时间轴
# =====================================

# 检查时间范围是否重叠
t_start = max(t1.min(), t2.min())
t_end = min(t1.max(), t2.max())

time_overlap = t_start < t_end

if not time_overlap:
    # 时间范围不重叠，使用合并后的完整时间范围
    t_start = min(t1.min(), t2.min())
    t_end = max(t1.max(), t2.max())
    print("警告：时间范围不重叠，使用合并后的时间轴")

t_common = np.arange(t_start, t_end, 0.01)

# =====================================
# 4. 插值
# =====================================

# 使用线性外推处理时间范围不重叠的情况（避免三次样条外推的剧烈振荡）
if time_overlap:
    fx1 = interp1d(t1, x1, kind='cubic', fill_value='extrapolate')
    fy1 = interp1d(t1, y1, kind='cubic', fill_value='extrapolate')
    fx2 = interp1d(t2, x2, kind='cubic', fill_value='extrapolate')
    fy2 = interp1d(t2, y2, kind='cubic', fill_value='extrapolate')
else:
    fx1 = interp1d(t1, x1, kind='linear', fill_value='extrapolate')
    fy1 = interp1d(t1, y1, kind='linear', fill_value='extrapolate')
    fx2 = interp1d(t2, x2, kind='linear', fill_value='extrapolate')
    fy2 = interp1d(t2, y2, kind='linear', fill_value='extrapolate')

x1_interp = fx1(t_common)
y1_interp = fy1(t_common)

x2_interp = fx2(t_common)
y2_interp = fy2(t_common)

# =====================================
# 5. 时间偏差估计
# =====================================

if not time_overlap:
    dt = 0
    print("时间范围不重叠，假设无时间偏差")
else:
    corr = correlate(x1_interp, x2_interp, mode='full')
    lag = np.argmax(corr) - (len(x2_interp) - 1)
    dt = lag * 0.01
    print("时间偏差 dt =", dt)

# =====================================
# 6. 时间修正
# =====================================

t2_corrected = t2 + dt

fx2_corrected = interp1d(
    t2_corrected,
    x2,
    kind='cubic',
    fill_value='extrapolate'
)

fy2_corrected = interp1d(
    t2_corrected,
    y2,
    kind='cubic',
    fill_value='extrapolate'
)

x2_aligned = fx2_corrected(t_common)
y2_aligned = fy2_corrected(t_common)

# =====================================
# 7. 系统偏差检验（重点）
# =====================================

bx = 0
by = 0

if time_overlap:
    dx = x1_interp - x2_aligned
    dy = y1_interp - y2_aligned

    # 单样本t检验
    tx, px = ttest_1samp(dx, 0)
    ty, py = ttest_1samp(dy, 0)

    print("X方向 p值 =", px)
    print("Y方向 p值 =", py)

    alpha = 0.05

    # =====================================
    # 8. 判断是否存在系统偏差
    # =====================================

    if px < alpha:
        bx = np.mean(dx)
        print("存在X方向系统偏差 bx =", bx)
    else:
        print("X方向不存在显著系统偏差")

    if py < alpha:
        by = np.mean(dy)
        print("存在Y方向系统偏差 by =", by)
    else:
        print("Y方向不存在显著系统偏差")
else:
    print("时间范围不重叠，跳过系统偏差检验")

# =====================================
# 9. 偏差修正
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

# 插值到10Hz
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
# 11. 卡尔曼融合
# =====================================

x_fusion = []
y_fusion = []

if time_overlap:
    x_est = x1_10[0]
    y_est = y1_10[0]

    P = 1
    Q = 0.01
    R = 0.1

    for i in range(len(t_10hz)):

        # 预测
        P = P + Q

        # 卡尔曼增益
        K = P / (P + R)

        # 测量值
        z_x = (x1_10[i] + x2_10[i]) / 2
        z_y = (y1_10[i] + y2_10[i]) / 2

        # 更新
        x_est = x_est + K * (z_x - x_est)
        y_est = y_est + K * (z_y - y_est)

        # 更新误差
        P = (1 - K) * P

        x_fusion.append(x_est)
        y_fusion.append(y_est)

    x_fusion = np.array(x_fusion)
    y_fusion = np.array(y_fusion)
else:
    # 时间不重叠，直接使用data5的原始数据插值到10Hz
    t1_10hz = np.arange(t1.min(), t1.max(), 0.1)
    x_fusion = interp1d(t1, x1, kind='cubic')(t1_10hz)
    y_fusion = interp1d(t1, y1, kind='cubic')(t1_10hz)
    t_10hz = t1_10hz
    print("时间范围不重叠，使用data5的轨迹")

# =====================================
# 12. 保存结果
# =====================================

result = pd.DataFrame({
    'time(s)': t_10hz,
    'x(m)': x_fusion,
    'y(m)': y_fusion
})

result.to_excel("problem3_result.xlsx", index=False)

print("结果已保存：problem3_result.xlsx")

# =====================================
# 13. 绘图
# =====================================

plt.figure(figsize=(10, 7))

plt.plot(
    x1,
    y1,
    'o-',
    alpha=0.5,
    label='Method 1'
)

plt.plot(
    x2,
    y2,
    's-',
    alpha=0.5,
    label='Method 2'
)

plt.plot(
    x_fusion,
    y_fusion,
    'k',
    linewidth=2,
    label='Fused Trajectory'
)

plt.xlabel("X/m")
plt.ylabel("Y/m")

plt.title("Problem 3: Fused Trajectory")

plt.legend()

plt.grid()

plt.savefig("problem3_plot.png")
plt.close()
print("融合完成")
