# main3D.py

from QLearning3D import * # 导入 QLearning3D.py 中的所有函数
import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D # 用于 3D 绘图

# --- 设置参数 ---
np.random.seed(42) # 设置随机种子以保证结果可复现
random.seed(42)    # 为 random 模块也设置种子

start = [0, 0, 0]      # 起点坐标 [x, y, z]
goal = [199, 199, 199] # 终点坐标 [x, y, z]
num_obstacles = 500    # 障碍物数量
env_size = 200         # 环境边界大小 (假设为 [0, env_size] for x, y, z)

# --- 生成点状障碍物 ---
# 在 [0, env_size] x [0, env_size] x [0, env_size] 范围内生成随机点
data = np.random.rand(num_obstacles, 3) * env_size
print(f"生成了 {len(data)} 个点状障碍物。")

# --- KD-Tree 划分参数 ---
# depth2D: XY平面划分深度
# depthZ: Z轴划分深度
# 总区域数 = 2^depth2D * 2^depthZ
depth2D = 2
depthZ = 1
print(f"KD-Tree 参数: depth2D={depth2D}, depthZ={depthZ} (总区域数: {2**depth2D * 2**depthZ})")

# --- 初始化列表用于记录结果 ---
T_RRT = [] # 记录每次模拟的 RRT 时间
T_RL = []  # 记录 Q-Learning 训练时间 (只记录一次)
SR = []    # 记录每次模拟的成功标志 (0 或 1)

# --- 1. KD-Tree 划分与区域定义 ---
try:
    medians2D = collect_medians_of_splits(data, depth2D)
    print("计算得到的 XY 平面中位数:", medians2D)
    mediansZ = collect_medians_z(data, depthZ, depth=1, medians_z=None)
    print("计算得到的 Z 轴中位数:", mediansZ)
    AllMedians = medians2D + mediansZ # 合并所有中位数

    startZone = Final_zone(start, medians2D, mediansZ, depth2D, depthZ)
    goalZone = Final_zone(goal, medians2D, mediansZ, depth2D, depthZ)
    print(f"起点所在区域索引: {startZone}, 终点所在区域索引: {goalZone}")

    # 创建区域边界定义
    zones = create_zone(data, depth2D, depthZ, boundry=env_size)
    print(f"成功创建 {len(zones)} 个区域的边界定义。")

    if startZone is None or goalZone is None or startZone >= len(zones) or goalZone >= len(zones):
         raise ValueError("计算出的起点或终点区域索引无效。")

except Exception as e:
    print(f"错误：在 KD-Tree 划分或区域定义阶段发生错误: {e}")
    exit()

# --- 2. 邻接矩阵 ---
try:
    # 获取基于几何的初始邻接矩阵
    adjacency_matrix = get_adjacency_matrix(zones, depth2D)
    print("已生成基于几何的初始邻接矩阵。")

    # --- 可选：基于障碍物的连通性检查 ---
    # 注意：QLearning3D.py 中的 ZoneConnectivity 和 is_accessible 是为点状障碍物设计的
    # 如果要启用，请取消下面的注释
    # print("开始检查区域连通性 (基于点状障碍物)...")
    # gammaC_threshold = 5.0 # 设置障碍物间隙阈值
    # adjacency_matrix = ZoneConnectivity(zones, data, adjacency_matrix, gammaC=gammaC_threshold)
    # print(f"连通性检查完成。更新后的邻接矩阵:\n{adjacency_matrix}")
    # --- 结束可选部分 ---

except Exception as e:
    print(f"错误：在处理邻接矩阵时发生错误: {e}")
    exit()

# --- 3. 奖励函数设置 ---
try:
    # 计算区域障碍物密度 (DofZ)
    DofZ = get_DofZ(data, medians2D, mediansZ, depth2D, depthZ, zones)
    print("区域障碍物密度 (DofZ) 计算完成。")
    # 计算区域中心到目标的距离
    dist = distances(zones, goal, normalized=True)
    print("区域到目标的距离计算完成。")
    # 设置状态-动作奖励
    AllStatesActions = setReward(adjacency_matrix, DofZ, dist, depth2D) # 注意: setReward 可能只用了 depth2D
    print("状态-动作奖励 (AllStatesActions) 设置完成。")
except Exception as e:
    print(f"错误：在设置奖励函数时发生错误: {e}")
    exit()

# --- 4. Q-Learning 训练 ---
gamma = 0.9      # 折扣因子
episodes = 2000  # 训练回合数
epsilon = 0.9    # 探索率 (可能需要调整或使用衰减策略)
alpha = 0.1      # 学习率

print(f"开始 Q-Learning 训练 (回合数: {episodes})...")
startRL = time.time()
try:
    # 调用 QLearning3D.py 中的 train 函数
    Q, policy = train(depth2D, episodes, alpha, gamma, epsilon, AllStatesActions, goalZone)
    endRL = time.time()
    T_RL.append(endRL - startRL) # 记录训练时间
    print(f"Q-Learning 训练完成，耗时: {T_RL[0]:.2f} 秒。")

    # 获取最终策略
    policy = get_final_policy(depth2D, Q, policy)
    print("最终学习到的策略:", policy.astype(int))
except Exception as e:
    print(f"错误：在 Q-Learning 训练过程中发生错误: {e}")
    exit()

# --- 5. 模拟与评估 ---
num_simulations = 1 # 要运行的模拟次数
print(f"\n开始进行 {num_simulations} 次路径规划模拟...")

# --- 检查函数定义 ---
def check_success(path, goal, time_elapsed, tolerance=1e-2):
    """检查路径是否成功到达目标点 (考虑时间)"""
    if not path:
        print("  模拟失败：未生成路径。")
        return 0
    # 路径可能是分段列表，取最后一个点的最后一个坐标
    final_state = path[-1]
    if isinstance(final_state, list): # 如果路径是列表的列表
         if not final_state:
              print("  模拟失败：路径最后一段为空。")
              return 0
         final_state = final_state[-1] # 取最后一段的最后一个点

    if not isinstance(final_state, (list, tuple)) or len(final_state) != 3:
         print(f"  模拟失败：最终状态格式无效: {final_state}")
         return 0

    print(f"  最终状态: {np.array(final_state).round(2)}")
    check = np.allclose(final_state, goal, atol=tolerance)
    print(f"  是否接近目标 ({tolerance}): {check}")
    if check:
        # 根据论文，可能没有严格的时间限制，这里可以调整
        time_limit = 10.0 # 设置一个宽松的时间限制 (秒)
        if time_elapsed > time_limit:
            print(f"  模拟成功 (但超时 > {time_limit}s): 0")
            return 0 # 认为超时是失败
        else:
            print(f"  模拟成功 (在时限内): 1")
            return 1
    else:
        print("  模拟失败：未到达目标。")
        return 0

# --- 运行多次模拟 ---
last_path = None # 保存最后一次模拟的路径用于绘图
last_iteration_count = 0 # 保存最后一次的迭代次数

for i in range(num_simulations):
    print(f"\n--- 模拟次数: {i+1}/{num_simulations} ---")
    try:
        # 调用 QLearning3D.py 中的 simulate3D 函数
        sim_time, path_segments, done, iteration_count = simulate3D(zones, policy, data, start, startZone, goal, goalZone)

        T_RRT.append(sim_time) # 记录 RRT 时间
        last_iteration_count = iteration_count # 更新最后一次迭代次数

        # 将分段路径合并为一个列表
        current_path = []
        if path_segments:
             for segment in path_segments:
                  if segment: # 跳过空的段
                       if not current_path:
                            current_path.extend(segment)
                       elif np.allclose(current_path[-1], segment[0], atol=1e-5):
                            current_path.extend(segment[1:])
                       else: # 如果有间隙，直接添加
                            current_path.extend(segment)

        last_path = current_path # 保存最后一次路径

        # 检查成功状态
        success_flag = check_success(current_path, goal, sim_time, tolerance=5.0) # 放宽目标容差
        SR.append(success_flag)
        print(f"  模拟 {i+1} RRT 时间: {sim_time:.3f}s, 成功标志: {success_flag}")

    except Exception as e:
        print(f"错误：在模拟次数 {i+1} 中发生错误: {e}")
        SR.append(0) # 记录为失败
        T_RRT.append(0) # 记录时间为 0

# --- 6. 结果统计与输出 ---
print("\n" + "="*30)
print("模拟结果统计:")
if SR:
    success_rate = SR.count(1) / len(SR) * 100
    print(f"  成功率: {success_rate:.2f}% ({SR.count(1)} / {len(SR)})")
else:
    print("  未能完成任何模拟。")

if T_RRT:
    mean_rrt_time = sum(T_RRT) / len(T_RRT) if len(T_RRT) > 0 else 0
    print(f"  平均 RRT 时间 (所有模拟): {mean_rrt_time:.3f} 秒")
    successful_rrt_times = [t for i, t in enumerate(T_RRT) if SR[i] == 1]
    if successful_rrt_times:
         mean_successful_rrt_time = sum(successful_rrt_times) / len(successful_rrt_times)
         print(f"  平均 RRT 时间 (仅成功模拟): {mean_successful_rrt_time:.3f} 秒")
    else:
         print("  没有成功的模拟来计算平均 RRT 时间。")

print(f"  Q-Learning 训练时间: {T_RL[0]:.2f} 秒" if T_RL else "Q-Learning 训练时间未记录。")
print(f"  最后一次模拟的 RRT 迭代次数: {last_iteration_count}")
print("="*30)

# --- 7. 3D 可视化 (显示最后一次模拟的路径) ---
print("准备 3D 可视化 (显示最后一次模拟的路径)...")
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# 绘制障碍物 (点状)
obstacle_xyz = np.array(data)
ax.scatter(obstacle_xyz[:, 0], obstacle_xyz[:, 1], obstacle_xyz[:, 2], c='gray', marker='x', s=10, label='Obstacles')

# 绘制最后一次模拟的路径
if last_path:
    path_xyz = np.array(last_path)
    if path_xyz.ndim == 2 and path_xyz.shape[1] == 3: # 确保路径数据有效
        ax.plot(path_xyz[:, 0], path_xyz[:, 1], path_xyz[:, 2], c='r', linewidth=2, marker='.', markersize=3, label='Path (Last Run)')
    else:
        print("警告：最后一次模拟的路径数据格式无效，无法绘制。")
else:
    print("警告：最后一次模拟未生成有效路径，无法绘制。")

# 绘制起点和终点
ax.scatter(start[0], start[1], start[2], c='blue', marker='o', s=100, label='Start', depthshade=True)
ax.scatter(goal[0], goal[1], goal[2], c='lime', marker='*', s=150, label='Goal', depthshade=True)

# 设置坐标轴标签和标题
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('3D Path Planning using Zonal RL-RRT (Point Obstacles)')

# 设置坐标轴范围
ax.set_xlim(0, env_size)
ax.set_ylim(0, env_size)
ax.set_zlim(0, env_size)

# 添加图例
ax.legend()

# 显示图形
plt.show()
print("3D 可视化窗口已显示。")