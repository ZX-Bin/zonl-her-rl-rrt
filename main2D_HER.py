from QLearning2D import *
from QLearning_HER import train_with_her
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time
import random
import math

# 对比基线 Q-Learning 与 HER-Q-Learning

T_RRT = []
SR = []
start = [25, 25]
goal = [190, 190]
number_of_points = 200

# 固定随机种子，便于复现实验
np.random.seed(20)
random.seed(20)


def generate_random_non_overlapping_obstacles(number_of_points=500, x_range=(0, 200), y_range=(0, 200), min_distance=2.0):
    obstacles = []
    max_attempts = 100 * number_of_points
    attempts = 0
    while len(obstacles) < number_of_points and attempts < max_attempts:
        x = np.random.uniform(x_range[0], x_range[1])
        y = np.random.uniform(y_range[0], y_range[1])
        is_valid = True
        for obs in obstacles:
            dist = math.hypot(x - obs[0], y - obs[1])
            if dist < min_distance:
                is_valid = False
                break
        if is_valid:
            obstacles.append([x, y])
        attempts += 1
    if len(obstacles) < number_of_points:
        print(f"警告: 只生成了 {len(obstacles)}/{number_of_points} 个非重叠障碍点")
    return np.array(obstacles)


# 生成障碍
data = generate_random_non_overlapping_obstacles(number_of_points=number_of_points, x_range=(0, 200), y_range=(0, 200), min_distance=2.0)

# 分区与图结构
depth = 4
median = collect_medians_of_splits(data, depth)
print("medians", median)

goalZone = detect_zone(goal, median, depth)
startZone = detect_zone(start, median, depth)
print("startZone, goalZone", startZone, goalZone)
_, zones = creat_zones(median, depth)
adjMatrix = get_adjacency_matrix(zones, depth)
adjMatrix = ZoneConnectivity(zones, data, adjMatrix, gammaC=1)
DofZ = get_DZ(data, median, zones, depth, normalized=False)
dist = distances(zones, goal, normalized=True)
AllStateActions = setReward(adjMatrix, DofZ, dist, depth)

# 训练参数（增大 episodes 并支持多次运行取平均）
gamma = 0.9
episodes = 500  # 建议 300~500 范围
epsilon = 0.9
alpha = 0.1
num_runs = 5   # 多次运行次数，计算平均

print("== 多次运行开始 ==")

# 评估工具
def check_success(path, goal, time, tolerance=1e-2):
    if not path:
        return 0
    final_state = path[-1]
    check = np.allclose(final_state, goal, atol=tolerance)
    if check:
        return 1 if time <= 5 else 0
    return 0

def moving_average(arr, window=20):
    if not arr:
        return np.array([])
    w = max(1, min(window, len(arr)))
    cumsum = np.cumsum(np.insert(arr, 0, 0))
    ma = (cumsum[w:] - cumsum[:-w]) / float(w)
    if len(ma) == 0:
        return np.array(arr, dtype=float)
    pad = np.full(w - 1, ma[0])
    return np.concatenate([pad, ma])

def episodes_to_threshold(rewards_ma, ratio=0.8):
    if rewards_ma.size == 0:
        return -1
    target = ratio * np.max(rewards_ma)
    for i, v in enumerate(rewards_ma):
        if v >= target:
            return i + 1
    return -1

# 累计器
base_last_rewards = []
her_last_rewards = []
base_RL_times = []
her_RL_times = []
base_RRT_times = []
her_RRT_times = []
base_successes = []
her_successes = []
base_ma_list = []
her_ma_list = []
base_ep80_list = []
her_ep80_list = []

# 为保证环境一致性，障碍与分区不变；通过更换随机种子来体现训练随机性
last_paths = None  # 保存最后一轮的路径用于绘图

for run in range(1, num_runs + 1):
    np.random.seed(20 + run)
    random.seed(20 + run)

    print(f"== Run {run}/{num_runs} | Baseline 训练 ==")
    startRL = time.time()
    Q_base, policy_base, Reward_base = train(depth, episodes, alpha, gamma, epsilon, AllStateActions, goalZone)
    endRL = time.time()
    policy_base = get_final_policy(depth, Q_base, policy_base)

    print(f"== Run {run}/{num_runs} | HER 训练 ==")
    startHER = time.time()
    Q_by_goal, policy_her, Reward_her = train_with_her(
        depth, episodes, alpha, gamma, epsilon, AllStateActions, goalZone,
        her_k=8, her_strategy="future+final", csv_path="her_reward_vs_episode.csv", verbose=False,
        epsilon_end=0.05, step_penalty=1.0, goal_reward=100.0, invalid_penalty=-100.0)
    endHER = time.time()

    # 模拟一次路径（记录RRT时间/成功）
    Time_base, path_base, *_ = simulate2D(zones, policy_base, data, start, startZone, goal, goalZone)
    path_flat_base = [p for seg in path_base if seg for p in seg]
    Time_her, path_her, *_ = simulate2D(zones, policy_her, data, start, startZone, goal, goalZone)
    path_flat_her = [p for seg in path_her if seg for p in seg]

    # 记录指标
    base_last_rewards.append(Reward_base[-1] if Reward_base else float('nan'))
    her_last_rewards.append(Reward_her[-1] if Reward_her else float('nan'))
    base_RL_times.append(endRL - startRL)
    her_RL_times.append(endHER - startHER)
    base_RRT_times.append(Time_base)
    her_RRT_times.append(Time_her)
    base_successes.append(check_success(path_flat_base, goal, Time_base))
    her_successes.append(check_success(path_flat_her, goal, Time_her))

    base_ma = moving_average(Reward_base, window=20)
    her_ma = moving_average(Reward_her, window=20)
    base_ma_list.append(base_ma)
    her_ma_list.append(her_ma)
    base_ep80_list.append(episodes_to_threshold(base_ma, 0.8))
    her_ep80_list.append(episodes_to_threshold(her_ma, 0.8))

    # 保存最后一轮路径用于绘制路径图
    last_paths = (path_flat_base, path_flat_her)

# 计算均值/标准差
def mean_std(arr):
    return (float(np.nanmean(arr)) if len(arr) else float('nan'),
            float(np.nanstd(arr)) if len(arr) else float('nan'))

mean_base_RL, std_base_RL = mean_std(base_RL_times)
mean_her_RL, std_her_RL = mean_std(her_RL_times)
mean_base_RRT, std_base_RRT = mean_std(base_RRT_times)
mean_her_RRT, std_her_RRT = mean_std(her_RRT_times)
mean_base_lastR, std_base_lastR = mean_std(base_last_rewards)
mean_her_lastR, std_her_lastR = mean_std(her_last_rewards)
mean_base_SR, std_base_SR = mean_std(base_successes)
mean_her_SR, std_her_SR = mean_std(her_successes)
mean_base_ep80, std_base_ep80 = mean_std(base_ep80_list)
mean_her_ep80, std_her_ep80 = mean_std(her_ep80_list)

# 平均曲线（按元素均值）
avg_base_ma = np.mean(np.vstack(base_ma_list), axis=0) if base_ma_list else np.array([])
avg_her_ma = np.mean(np.vstack(her_ma_list), axis=0) if her_ma_list else np.array([])

# 评估：绘制最后一轮路径
fig, ax = plt.subplots(figsize=(10, 10))
path_flat_base, path_flat_her = last_paths if last_paths is not None else ([], [])

# 画图：障碍物
for obstacle in data:
    circle = patches.Circle((obstacle[0], obstacle[1]), radius=1, edgecolor='black', facecolor='gray')
    ax.add_patch(circle)

# 画路径
if path_flat_base:
    ax.plot([p[0] for p in path_flat_base], [p[1] for p in path_flat_base], label='Baseline Path', color='blue')
if path_flat_her:
    ax.plot([p[0] for p in path_flat_her], [p[1] for p in path_flat_her], label='HER Path', color='orange')

# 起点终点
ax.scatter(start[0], start[1], c='red', marker='o', label='Start')
ax.scatter(goal[0], goal[1], c='green', marker='x', label='Goal')

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_title('2D Path Planning: Baseline vs HER')
ax.legend()
plt.xlim(0, 200)
plt.ylim(0, 200)
plt.gca().set_aspect('equal', adjustable='box')

# 新增图：平均滚动奖励曲线（多次运行的元素均值）
fig2, ax2 = plt.subplots(figsize=(10, 5))
if avg_base_ma.size > 0:
    ax2.plot(range(1, len(avg_base_ma) + 1), avg_base_ma, color='blue', label='Baseline Avg MA(20)')
if avg_her_ma.size > 0:
    ax2.plot(range(1, len(avg_her_ma) + 1), avg_her_ma, color='red', label='HER Avg MA(20)')
ax2.set_xlabel('Episode')
ax2.set_ylabel('Reward (Moving Avg)')
ax2.set_title('Convergence (Averaged MA over Runs): Baseline vs HER')
ax2.legend()
plt.show()

# 打印对比结果
print("==== 对比结果 ====")
print(f"Baseline RL time: {mean_base_RL:.4f}s ± {std_base_RL:.4f}s | HER RL time: {mean_her_RL:.4f}s ± {std_her_RL:.4f}s")
print(f"Baseline RRT time: {mean_base_RRT:.4f}s ± {std_base_RRT:.4f}s | HER RRT time: {mean_her_RRT:.4f}s ± {std_her_RRT:.4f}s")
print(f"Baseline last reward: {mean_base_lastR:.2f} ± {std_base_lastR:.2f} | HER last reward: {mean_her_lastR:.2f} ± {std_her_lastR:.2f}")
print(f"Baseline success: {mean_base_SR:.2f} ± {std_base_SR:.2f} | HER success: {mean_her_SR:.2f} ± {std_her_SR:.2f}")
print(f"Convergence (80% of max MA): baseline_ep={mean_base_ep80:.1f} ± {std_base_ep80:.1f}, her_ep={mean_her_ep80:.1f} ± {std_her_ep80:.1f}")
