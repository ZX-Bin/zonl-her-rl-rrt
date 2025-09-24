# visualization_enhanced.py

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import math

def plot_zone_regions(ax, zones, selected_zones=None):
    """
    Enhanced zone plotting with highlighted selected zones
    """
    if selected_zones is None:
        selected_zones = set()
    else:
        selected_zones = set(selected_zones)
    
    for i, (xmin, ymin, xmax, ymax) in enumerate(zones):
        width = xmax - xmin
        height = ymax - ymin
        
        # Color zones based on selection
        if i in selected_zones:
            rect = patches.Rectangle((xmin, ymin), width, height,
                                    fill=True, facecolor='peachpuff', edgecolor='gray', 
                                    linestyle='-', linewidth=1.5, zorder=0, alpha=0.6)
        else:
            rect = patches.Rectangle((xmin, ymin), width, height,
                                    fill=False, edgecolor='gray', 
                                    linestyle='-', linewidth=1.5, zorder=1)
        
        ax.add_patch(rect)
        
        # Zone label
        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2
        ax.text(cx, cy, f"Z{i}", color="blue", ha="center", va="center", 
                fontsize=12, fontweight='bold', zorder=5)

def plot_complex_obstacles(ax, obstacles):
    """
    Plot various shapes of obstacles
    
    Parameters:
    - ax: matplotlib axes
    - obstacles: list of Obstacle objects
    """
    for obstacle in obstacles:
        if hasattr(obstacle, '__class__'):
            class_name = obstacle.__class__.__name__
            
            if class_name == 'CircleObstacle':
                circle = plt.Circle(obstacle.center, obstacle.radius, 
                                    edgecolor='black', facecolor='black', zorder=2)
                ax.add_patch(circle)
                
            elif class_name == 'RectangleObstacle':
                width = obstacle.x_max - obstacle.x_min
                height = obstacle.y_max - obstacle.y_min
                rect = patches.Rectangle((obstacle.x_min, obstacle.y_min), width, height,
                                        edgecolor='black', facecolor='black', zorder=2)
                ax.add_patch(rect)
                
            elif class_name == 'TriangleObstacle':
                triangle = patches.Polygon(obstacle.vertices, closed=True,
                                          edgecolor='black', facecolor='black', zorder=2)
                ax.add_patch(triangle)
                
            elif class_name == 'EllipseObstacle':
                ellipse = patches.Ellipse(obstacle.center, 2*obstacle.a, 2*obstacle.b,
                                         angle=math.degrees(obstacle.angle),
                                         edgecolor='black', facecolor='black', zorder=2)
                ax.add_patch(ellipse)

def plot_rrt_trees(ax, tree_a, tree_b=None):
    """
    绘制 RRT 树，使用更浅、更细的线条。
    """
    # 定义通用样式
    common_style = {'linewidth': 0.4,  # 更细的线宽
                    'alpha': 0.3,      # 更高的透明度
                    'zorder': 1}       # 确保在路径和子目标之下

    # 绘制树 A (例如，浅蓝色)
    if tree_a:
        for node in tree_a:
            if node.parent:
                x_values = [node.point[0], node.parent.point[0]]
                y_values = [node.point[1], node.parent.point[1]]
                ax.plot(x_values, y_values, c='lightblue', **common_style)

    # 绘制树 B (例如，浅绿色)
    if tree_b:
        for node in tree_b:
            if node.parent:
                x_values = [node.point[0], node.parent.point[0]]
                y_values = [node.point[1], node.parent.point[1]]
                ax.plot(x_values, y_values, c='lightgreen', **common_style)
def plot_path(ax, path, color='red', linewidth=2.5, style='-'):
    """Plot the final path"""
    if path and len(path) > 1:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, c=color, linewidth=linewidth, linestyle=style, label='Path', zorder=4)

def plot_subgoals(ax, subgoals):
    """Plot subgoals used for path planning"""
    if subgoals:
        xs = [p[0] for p in subgoals]
        ys = [p[1] for p in subgoals]
        ax.scatter(xs, ys, c='orange', marker='*', s=150, label='Subgoals', zorder=5, edgecolors='black')

def plot_planning_result(start, goal, path, obstacles, zones=None, tree_a=None, tree_b=None, 
                         subgoals=None, path_length=None, planning_time=None):
    """
    Comprehensive visualization of the planning result
    
    Parameters:
    - start: tuple, start position
    - goal: tuple, goal position
    - path: list of points, the planned path
    - obstacles: list of Obstacle objects
    - zones: list of [xmin, ymin, xmax, ymax], zone boundaries
    - tree_a, tree_b: RRT trees
    - subgoals: list of subgoal points
    - path_length: float, length of the path
    - planning_time: float, time taken for planning
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot zone regions
    if zones:
        selected_zones = []
        if path and len(path) > 1:
            # Find zones that the path goes through
            for zone_idx, (xmin, ymin, xmax, ymax) in enumerate(zones):
                for point in path:
                    if (point[0] >= xmin and point[0] <= xmax and 
                        point[1] >= ymin and point[1] <= ymax):
                        selected_zones.append(zone_idx)
                        break
        # plot_zone_regions(ax, zones, selected_zones)
    
    # Plot obstacles
    plot_complex_obstacles(ax, obstacles)
    
    # Plot RRT trees
    if tree_a or tree_b:
        plot_rrt_trees(ax, tree_a, tree_b)
    
    # Plot path
    if path:
        plot_path(ax, path)
    
    # Plot subgoals
    if subgoals:
        plot_subgoals(ax, subgoals)
    
    # Plot start and goal
    ax.scatter(start[0], start[1], c='#1f77b4', marker='o', s=250, 
               label='Start', edgecolors='black', linewidths=1.5, zorder=10)
    ax.scatter(goal[0], goal[1], c='#d62728', marker='X', s=250, 
               label='Goal', edgecolors='black', linewidths=1.5, zorder=10)
    
    # Set title with planning info
    title = "ZRL-RRT"
    # if path_length is not None:
    #     title += f" | Path Length: {path_length:.2f}"
    # if planning_time is not None:
    #     title += f" | Planning Time: {planning_time:.3f}s"
    ax.set_title(title)
    
    # Set axis labels and limits
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(loc='upper right')
    
    # Return the figure for further customization
    return fig, ax