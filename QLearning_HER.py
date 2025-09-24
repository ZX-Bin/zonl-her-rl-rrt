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


def _linear_decay(eps_start: float, eps_end: float, cur_step: int, total_steps: int) -> float:
    """线性衰减探索率。"""
    frac = min(1.0, max(0.0, cur_step / max(1, total_steps)))
    return eps_start + (eps_end - eps_start) * frac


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
                   her_k: int = 8,
                   her_strategy: str = "future+final",
                   csv_path: str = "her_reward_vs_episode.csv",
                   verbose: bool = True,
                   epsilon_end: float = 0.05,
                   step_penalty: float = 1.0,
                   goal_reward: float = 100.0,
                   invalid_penalty: float = -100.0) -> Tuple[Dict[int, np.ndarray], np.ndarray, List[float]]:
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
        eps_t = _linear_decay(epsilon, epsilon_end, ep, episodes - 1)

        # 在线更新主目标的 Q，并收集轨迹
        while True:
            A = _epsilon_greedy_action(policy_main, state, num_states, eps_t)
            newState, reward = environment(allStateActions, state, A, goal,
                                           goal_reward=goal_reward,
                                           step_penalty=step_penalty,
                                           invalid_penalty=invalid_penalty)

            # Q 更新（针对主目标，终止不自举）
            Qm = Q_by_goal[goal]
            if newState == goal:
                target = reward
            else:
                target = reward + gamma * max(Qm[newState])
            Qm[state, newState] = Qm[state, newState] + alpha * (target - Qm[state, newState])

            # 轨迹存储
            episode_traj.append((state, A, newState))

            state = newState
            policy_main = policyImprovementUsing(Qm)
            ep_reward += reward

            if newState == goal:
                break

        # HER 回放：future / final / future+final
        if len(episode_traj) > 0:
            final_goal = episode_traj[-1][2]
            for t, (s_t, a_t, s_tp1) in enumerate(episode_traj):
                goals_sample: List[int] = []
                if "future" in her_strategy:
                    future_states = [stp1 for (_, _, stp1) in episode_traj[t:]]
                    if len(future_states) > 0:
                        k = min(her_k, len(future_states))
                        goals_sample.extend(random.sample(future_states, k))
                if "final" in her_strategy and final_goal not in goals_sample:
                    goals_sample.append(final_goal)

                for g_prime in goals_sample:
                    ns, r_her = environment(allStateActions, s_t, a_t, g_prime,
                                            goal_reward=goal_reward,
                                            step_penalty=step_penalty,
                                            invalid_penalty=invalid_penalty)
                    Qg = Q_by_goal[g_prime]
                    if ns == g_prime:
                        target = r_her  # 终止不自举
                    else:
                        target = r_her + gamma * max(Qg[ns])
                    Qg[s_t, ns] = Qg[s_t, ns] + alpha * (target - Qg[s_t, ns])

        reward_per_episode.append(ep_reward)
        if verbose and (ep % max(1, episodes // 10) == 0 or ep == episodes - 1):
            print(f"[HER] Episode {ep+1}/{episodes}: eps={eps_t:.3f}, steps={len(episode_traj)}, reward(main)={ep_reward:.2f}")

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
