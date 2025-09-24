# --- START OF FILE RRT.py ---
import numpy as np
import random
import math
import matplotlib.pyplot as plt
import time

class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None

def distance_nodes(node1, node2):
    return math.sqrt((node1.x - node2.x) ** 2 + (node1.y - node2.y) ** 2)

def steer(from_node, to_point, step_size):
    """ 
    从现有节点(from_node)朝目标坐标(to_point)方向延伸step_size的距离
    如果dist < step_size，直接返回目标点，否则返回插值后的点
    """
    dist = distance_nodes(from_node, Node(*to_point))
    if dist < step_size:
        return to_point
    else:
        theta = math.atan2(to_point[1] - from_node.y, to_point[0] - from_node.x)
        new_x = from_node.x + step_size * math.cos(theta)
        new_y = from_node.y + step_size * math.sin(theta)
        return (new_x, new_y)

def sample_envir(min_x, max_x, min_y, max_y):
    """ 在给定范围内随机采样一个(x,y) """
    return (random.uniform(min_x, max_x), random.uniform(min_y, max_y))

def check_collision_point(point_coords, obstacles, safe_distance=1.0):
    """ 
    简单点碰撞检测：若与任何障碍中心距离 <= safe_distance + 1.0 则判定碰撞 
    （这里 1.0 可以理解为障碍物自身半径的一个假设，也可以替换成每个障碍的实际半径）
    """
    for obs_x, obs_y in obstacles:
        dist = math.sqrt((point_coords[0] - obs_x) ** 2 + (point_coords[1] - obs_y) ** 2)
        if dist <= safe_distance + 1.0:  # obstacle radius
            return True
    return False

def check_collision_line(from_node, to_coords, obstacles, safe_distance=1.0, segment_resolution=1.0):
    """
    线段级别碰撞检测 (可选):
    在 from_node -> to_coords 这条线段上做若干采样点, 
    如果任何采样点和障碍物碰撞, 则判定该线段不可行.
    segment_resolution: 取样步长, 值越小越精细, 检测更严格, 但速度更慢.
    """
    dist = distance_nodes(from_node, Node(*to_coords))
    steps = int(dist // segment_resolution)
    if steps == 0:
        # 距离不足一个分辨率, 直接用点检测
        return check_collision_point(to_coords, obstacles, safe_distance)
    
    dx = (to_coords[0] - from_node.x) / steps
    dy = (to_coords[1] - from_node.y) / steps

    for i in range(1, steps+1):
        sample_x = from_node.x + i * dx
        sample_y = from_node.y + i * dy
        if check_collision_point((sample_x, sample_y), obstacles, safe_distance):
            return True
    return False

def remove_redundant_points(path, tolerance=1e-5):
    """
    去除路径中相邻重复或在同一直线方向上的冗余节点。
    这里给出一种常见的“线性化”简化思路:
     1. 如果相邻节点坐标重复, 去除后一个;
     2. 如果三点(A,B,C)几乎共线, 中间点B可省略, 以减少路径节点数量.
    """
    if not path or len(path) < 3:
        return path  # 太短,无需简化
    
    simplified = [path[0]]  # 先把第一个点加进去
    for i in range(1, len(path)-1):
        prev_pt = np.array(simplified[-1])
        curr_pt = np.array(path[i])
        next_pt = np.array(path[i+1])

        # 情形1: 连续重复
        if np.allclose(curr_pt, prev_pt, atol=tolerance):
            # 跳过curr_pt
            continue
        
        # 情形2: 三点共线?
        vec1 = curr_pt - prev_pt
        vec2 = next_pt - curr_pt
        cross_val = abs(vec1[0]*vec2[1] - vec1[1]*vec2[0])
        if cross_val <= tolerance:
            # 说明几乎共线, 需要决定是否省略中间点
            # 如果大小方向一致,并且中间点在直线上,可以跳过
            # 这里做一个简单判断
            dot_val = np.dot(vec1, vec2)
            if dot_val >= 0:
                # 表示方向相同,可以跳过中间点
                continue

        # 如果都没满足,则把curr_pt放入
        simplified.append(path[i])

    # 最后一个点
    if not np.allclose(simplified[-1], path[-1], atol=tolerance):
        simplified.append(path[-1])

    return simplified

def RRT2D(start_point, goal_point, start_zone, goal_zone, obstacles,
         iterations=10000, step_size=5.0, goal_tolerance=5.0,
         safe_distance=1.0,
         use_line_collision=False):
    """
    改进后的 RRT 版本:
      - 可选用线段碰撞检测 (use_line_collision)
      - 在返回最终路径时做“去除重复路径点”等后处理
    """
    start_node = Node(start_point[0], start_point[1])
    goal_node = Node(goal_point[0], goal_point[1])
    nodes = [start_node]
    iteration_count = 0

    min_x = min(start_zone[0], goal_zone[0])
    min_y = min(start_zone[1], goal_zone[1])
    max_x = max(start_zone[2], goal_zone[2])
    max_y = max(start_zone[3], goal_zone[3])

    start_time = time.time()

    for i in range(iterations):
        iteration_count += 1
        # 1) 随机采样
        rand_point = sample_envir(min_x, max_x, min_y, max_y)

        # 2) 找离rand_point最近的节点
        nearest_node = None
        min_dist = float('inf')
        for node in nodes:
            d = distance_nodes(node, Node(*rand_point))
            if d < min_dist:
                min_dist = d
                nearest_node = node

        # 3) steer得到新节点
        if nearest_node:
            new_point = steer(nearest_node, rand_point, step_size)

            # 4) 碰撞检测(点 or 线段)
            collision_detected = False
            if use_line_collision:
                # 严格的线段检测(推荐), 速度可能稍慢
                collision_detected = check_collision_line(nearest_node, new_point, 
                                                          obstacles, 
                                                          safe_distance=safe_distance, 
                                                          segment_resolution=1.0)
            else:
                # 简单的点碰撞检测
                collision_detected = check_collision_point(new_point, 
                                                          obstacles, 
                                                          safe_distance=safe_distance)

            if not collision_detected:
                # 通过
                new_node = Node(new_point[0], new_point[1])
                new_node.parent = nearest_node
                nodes.append(new_node)

                # 5) 检查是否到达Goal
                if distance_nodes(new_node, goal_node) < goal_tolerance:
                    goal_node.parent = new_node
                    # 回溯路径
                    path = []
                    current = goal_node
                    while current:
                        path.append((current.x, current.y))
                        current = current.parent
                    path = path[::-1]

                    # 6) 去除路径中重复&冗余点
                    path = remove_redundant_points(path, tolerance=1e-5)

                    total_time = time.time() - start_time
                    return total_time, path, True, iteration_count

    # 若无法在iteration内找到
    total_time = time.time() - start_time
    return total_time, None, False, iteration_count

# --- END OF FILE RRT.py ---
