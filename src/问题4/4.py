import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

# ======================================
# 1. 读取机器人轨迹
# ======================================

traj = pd.read_excel("problem3_result.xlsx")

t = traj.iloc[:, 0].values
x = traj.iloc[:, 1].values
y = traj.iloc[:, 2].values

# 使用Savitzky-Golay滤波平滑数据（更大窗口获得更平滑的轨迹）
x = savgol_filter(x, 101, 3)
y = savgol_filter(y, 101, 3)

dt = np.diff(t).mean()  # 使用实际平均时间间隔
print("实际时间间隔 dt =", dt)

# ======================================
# 2. 计算速度
# ======================================

vx = np.gradient(x, dt)
vy = np.gradient(y, dt)
v = np.sqrt(vx**2 + vy**2)

# ======================================
# 3. 计算加速度
# ======================================

ax = np.gradient(vx, dt)
ay = np.gradient(vy, dt)
a = np.sqrt(ax**2 + ay**2)

# ======================================
# 4. 读取目标点
# ======================================

targets = pd.read_excel("附件4.xlsx")

tx = targets.iloc[:, 1].values  # X坐标
ty = targets.iloc[:, 2].values  # Y坐标

# ======================================
# 5. 参数设置（题目修正）
# ======================================

# 射击约束
shoot_min_dist = 5
shoot_max_dist = 30
v_max_shoot = 2.0
a_max_shoot = 1.5
shoot_prepare_time = 1.5

# 拍照约束
photo_min_dist = 10
photo_max_dist = 40
v_max_photo = 1.5
a_max_photo = 1.5
photo_prepare_time = 0.5

angle_min_diff = np.deg2rad(60)

# ======================================
# 6. 稳定性检查函数
# ======================================

def check_stable(v, a, k, window, v_max, a_max, dt):
    start = max(0, k - int(window / dt))
    return np.all(v[start:k] <= v_max) and np.all(a[start:k] <= a_max)

# ======================================
# 7. 射击任务规划
# ======================================

shoot_results = []

for i in range(len(tx)):

    best_time = None

    for k in range(len(t)):

        d = np.sqrt((x[k] - tx[i])**2 + (y[k] - ty[i])**2)

        # 距离约束
        if not (shoot_min_dist <= d <= shoot_max_dist):
            continue

        # 速度加速度约束
        if v[k] > v_max_shoot or a[k] > a_max_shoot:
            continue

        # 1.5s准备稳定性
        if not check_stable(v, a, k, shoot_prepare_time,
                            v_max_shoot, a_max_shoot, dt):
            continue

        best_time = t[k]
        break

    shoot_results.append(best_time)

# ======================================
# 8. 拍照任务规划
# ======================================

photo_results = []

for i in range(len(tx)):

    photo_times = []
    photo_angles = []

    for k in range(len(t)):

        d = np.sqrt((x[k] - tx[i])**2 + (y[k] - ty[i])**2)

        # 距离约束
        if not (photo_min_dist <= d <= photo_max_dist):
            continue

        # 速度加速度约束
        if v[k] > v_max_photo or a[k] > a_max_photo:
            continue

        theta = np.arctan2(ty[i] - y[k], tx[i] - x[k])

        # 角度约束（≥60°）
        if any(abs(theta - old) < angle_min_diff for old in photo_angles):
            continue

        # 0.5s稳定性
        if not check_stable(v, a, k, photo_prepare_time,
                            v_max_photo, a_max_photo, dt):
            continue

        photo_times.append(t[k])
        photo_angles.append(theta)

    photo_results.append(photo_times)

# ======================================
# 9. 输出结果
# ======================================

result = pd.DataFrame({
    'target_id': np.arange(len(tx)),
    'shoot_time': shoot_results,
    'photo_count': [len(p) for p in photo_results]
})

result.to_excel("result.xlsx", index=False)

# ======================================
# 10. 可视化
# ======================================

plt.figure(figsize=(10, 8))

plt.plot(x, y, label='Robot Trajectory')
plt.scatter(tx, ty, c='r', label='Targets')

plt.xlabel("X / m")
plt.ylabel("Y / m")
plt.title("Task Planning Result")

plt.legend()
plt.grid()

plt.savefig("task_plot.png")
plt.close()

print("任务规划完成")
print("结果已保存：result.xlsx")



print("任务规划完成")
print("结果已保存：result.xlsx")
print("图形已保存：task_plot.png")
