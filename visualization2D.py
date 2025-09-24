# visualization2D.py

import matplotlib.pyplot as plt
import matplotlib.patches as patches

def plot_zones(ax, zones):
    """
    在已有的 Matplotlib Axes ax 上，绘制若干 zone 的矩形范围
    zones: 列表，每个元素是 [xmin, ymin, xmax, ymax]
    """
    for i, (xmin, ymin, xmax, ymax) in enumerate(zones):
        width = xmax - xmin
        height = ymax - ymin
        rect = patches.Rectangle((xmin, ymin), width, height,
                                 fill=False, edgecolor='blue', 
                                 linestyle='--', linewidth=1.5)
        ax.add_patch(rect)
        # 在矩形中心标注 Zone 编号
        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2
        ax.text(cx, cy, f"Z{i}", color="blue", ha="center", va="center", fontsize=12, fontweight='bold')

def plot_2D_path(data, path, start, goal, 
                 safe_sub_goal=None, title="2D Path Planning", 
                 zones=None, tree_a=None, tree_b=None):
    """
    绘制 2D 路径规划结果，包括障碍物、区域分区、RRT 树、路径、起点、终点、子目标。

    参数说明：
    - data: numpy array, 形状 (N, 2), 障碍物坐标
    - path: list of tuples, 每个元组是一个点
    - start: (x, y) 起点坐标
    - goal: (x, y) 终点坐标
    - safe_sub_goal: list of (x, y), 子目标坐标
    - title: 绘图标题
    - zones: list of [xmin, ymin, xmax, ymax], 区域分区
    - tree_a: list of Node, RRT 树 A
    - tree_b: list of Node, RRT 树 B
    """
    fig, ax = plt.subplots(figsize=(10,10))

    # 1) 绘制障碍物
    for obstacle in data:
        circle = patches.Circle((obstacle[0], obstacle[1]), radius=1, 
                                edgecolor='black', facecolor='gray')
        ax.add_patch(circle)

    # 2) 若传 zones，则画分区
    if zones is not None:
        plot_zones(ax, zones)

    # 3) 绘制 RRT 树
    if tree_a is not None:
        for node in tree_a:
            if node.parent:
                x_values = [node.point[0], node.parent.point[0]]
                y_values = [node.point[1], node.parent.point[1]]
                ax.plot(x_values, y_values, c='green', linewidth=0.5)
    if tree_b is not None:
        for node in tree_b:
            if node.parent:
                x_values = [node.point[0], node.parent.point[0]]
                y_values = [node.point[1], node.parent.point[1]]
                ax.plot(x_values, y_values, c='purple', linewidth=0.5)

    # 4) 绘制完整路径(红线)
    if path:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, c='red', linewidth=2, label='Path')

    # 5) 绘制起点、终点、子目标
    ax.scatter(start[0], start[1], c='red', marker='o', label='Start', s=100)
    ax.scatter(goal[0], goal[1], c='green', marker='x', label='Goal', s=100)
    if safe_sub_goal:
        xs_goal = [pt[0] for pt in safe_sub_goal]
        ys_goal = [pt[1] for pt in safe_sub_goal]
        ax.scatter(xs_goal, ys_goal, c='orange', marker='*', label='SubGoals', s=150)

    ax.legend()
    ax.set_xlim(0,200)
    ax.set_ylim(0,200)
    ax.set_aspect('equal', 'box')
    ax.set_title(title)
    plt.show()
