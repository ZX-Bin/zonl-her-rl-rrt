import numpy as np
import random
import csv
from typing import Dict, Tuple, List

# 依赖现有QLearning2D中的工具函数（奖励、策略改进等）
from QLearning2D import environment, policyImprovementUsing, get_final_policy


def _epsilon_greedy_action(policy: np.ndarray, state: int, num_states: int, epsilon: float) -> int:
    r = random.random()
    if r > epsilon:
        return int(policy[state])
    else:
        return int(random.randint(0, num_states - 1))


def _init_random_policy(num_states: int) -> np.ndarray:
    policy = np.zeros(num_states)
    for i in range(num_states):
        policy[i] = random.randint(0, num_states - 1)
    return policy


def get_final_policy_for_goal(depth: int, Q_by_goal: Dict[int, np.ndarray], goal: int) -> np.ndarray:
    """
    根据指定 goal（目标区块）从 Q_by_goal 中导出最终策略。
    Q_by_goal: dict[int, np.ndarray]，每个 goal 对应一个 (S x A) 的 Q 表。
    返回: 该 goal 的策略数组，长度为 numStates。
    """
    numStates = 2 ** depth
    Q_goal = Q_by_goal[goal]
    policy = np.zeros(numStates)
    return get_final_policy(depth, Q_goal, policy)


def train_with_her(max_depth: int,
                   episodes: int,
                   alpha: float,
                   gamma: float,
                   epsilon: float,
                   allStateActions: np.ndarray,
                   goal: int,
                   her_k: int = 4,
                   her_strategy: str = "future",
                   csv_path: str = "her_reward_vs_episode.csv",
                   verbose: bool = True) -> Tuple[Dict[int, np.ndarray], np.ndarray, List[float]]:
    """
    使用 HER(事后经验回放) 的基于目标 Q 学习（表格型）。

    关键点：
    - 目标条件化 Q(s, a | g)：为每个可能的目标区块 g 维护一张独立 Q 表。
    - 采集一条 episode 的轨迹后，使用 future 策略从后续时刻的状态作为伪目标 g'，
      生成额外的学习样本并执行 Q 更新，提高稀疏奖励下的学习效率。

    返回：
    - Q_by_goal: dict[int, np.ndarray]，每个目标区块对应一张 (S x A) 的 Q 表。
    - policy_main: 针对主目标 goal 的最终策略（长度为 S）。
    - reward_per_episode: 每回合在主目标下的累计奖励（未计入 HER 回放的“伪目标”奖励）。
    """
    num_states = 2 ** max_depth

    # 为每个可能的 goal 维护一张 Q 表，动作空间与状态空间一致（动作即“下一状态/下一分区”）。
    Q_by_goal: Dict[int, np.ndarray] = {g_idx: np.zeros((num_states, num_states)) for g_idx in range(num_states)}

    # 主目标的策略初始化
    policy_main = _init_random_policy(num_states)
    reward_per_episode: List[float] = []

    for ep in range(episodes):
        # 每回合从任意状态开始（保持与原 train 一致）
        state = random.randint(0, num_states - 1)
        episode_traj: List[Tuple[int, int, int]] = []  # (s, a, s')
        ep_reward = 0.0

        # 在线更新主目标的 Q，并收集轨迹
        while True:
            A = _epsilon_greedy_action(policy_main, state, num_states, epsilon)
            newState, reward = environment(allStateActions, state, A, goal)

            # Q 更新（针对主目标）
            Qm = Q_by_goal[goal]
            Qm[state, newState] = Qm[state, newState] + alpha * (reward + gamma * max(Qm[newState]) - Qm[state, newState])

            # 轨迹存储
            episode_traj.append((state, A, newState))

            state = newState
            policy_main = policyImprovementUsing(Qm)
            ep_reward += reward

            if newState == goal:
                break

        # HER 回放：对每个时间步，从后续访问到的状态中采样 her_k 个作为伪目标 g'
        if her_strategy == "future" and len(episode_traj) > 0:
            for t, (s_t, a_t, s_tp1) in enumerate(episode_traj):
                future_states = [stp1 for (_, _, stp1) in episode_traj[t:]]
                if len(future_states) == 0:
                    continue
                k = min(her_k, len(future_states))
                goals_sample = random.sample(future_states, k)
                for g_prime in goals_sample:
                    # 按 g' 重构奖励并进行 Q 更新（目标条件化）
                    ns, r_her = environment(allStateActions, s_t, a_t, g_prime)
                    Qg = Q_by_goal[g_prime]
                    Qg[s_t, ns] = Qg[s_t, ns] + alpha * (r_her + gamma * max(Qg[ns]) - Qg[s_t, ns])

        reward_per_episode.append(ep_reward)
        if verbose and (ep % max(1, episodes // 10) == 0 or ep == episodes - 1):
            print(f"[HER] Episode {ep+1}/{episodes}: steps={len(episode_traj)}, reward(main)={ep_reward:.2f}")

    # 写 CSV，便于对比
    try:
        with open(csv_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "Reward(main_goal)"])
            for ep_index, ep_r in enumerate(reward_per_episode, start=1):
                writer.writerow([ep_index, ep_r])
    except Exception as e:
        print(f"[HER] CSV 写入失败: {e}")

    # 返回主目标策略（也可用 get_final_policy_for_goal 重新计算一次稳健策略）
    policy_main = get_final_policy_for_goal(max_depth, Q_by_goal, goal)
    return Q_by_goal, policy_main, reward_per_episode
