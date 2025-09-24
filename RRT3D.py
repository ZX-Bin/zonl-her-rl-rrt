# 添加到 RRT.py 或创建一个新的 RRT3D.py

import numpy as np
import random
import math
import time

class Node3D: # 与 2D Node 类似，但有 z 坐标
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
        self.parent = None

def distance_nodes_3d(node1, node2):
    return math.sqrt((node1.x - node2.x)**2 + (node1.y - node2.y)**2 + (node1.z - node2.z)**2)

def steer_3d(from_node, to_point, step_size):
    """ 3D Steer function """
    temp_node = Node3D(to_point[0], to_point[1], to_point[2])
    dist = distance_nodes_3d(from_node, temp_node)
    if dist <= step_size:
        return to_point
    else:
        ratio = step_size / dist
        new_x = from_node.x + (to_point[0] - from_node.x) * ratio
        new_y = from_node.y + (to_point[1] - from_node.y) * ratio
        new_z = from_node.z + (to_point[2] - from_node.z) * ratio
        return (new_x, new_y, new_z)

def sample_envir_3d(min_x, max_x, min_y, max_y, min_z, max_z):
    """ Sample random point in 3D bounds """
    return (random.uniform(min_x, max_x),
            random.uniform(min_y, max_y),
            random.uniform(min_z, max_z))

def check_collision_point_3d(point_coords, obstacles, safe_distance=1.0):
    """ Simple point collision check in 3D (assumes point obstacles) """
    for obs_x, obs_y, obs_z in obstacles: # Assume obstacles is list of [x,y,z]
        dist = math.sqrt((point_coords[0] - obs_x)**2 + (point_coords[1] - obs_y)**2 + (point_coords[2] - obs_z)**2)
        # Assuming obstacle radius is 1.0 for simplicity, matching QLearning3D.py
        if dist <= safe_distance + 1.0:
            return True
    return False

def check_collision_line_3d(from_node, to_coords, obstacles, safe_distance=1.0, segment_resolution=1.0):
    """ Line segment collision check in 3D """
    to_node = Node3D(to_coords[0], to_coords[1], to_coords[2])
    dist = distance_nodes_3d(from_node, to_node)
    steps = int(dist // segment_resolution)
    if steps == 0:
        return check_collision_point_3d(to_coords, obstacles, safe_distance)

    dx = (to_coords[0] - from_node.x) / steps
    dy = (to_coords[1] - from_node.y) / steps
    dz = (to_coords[2] - from_node.z) / steps

    for i in range(1, steps + 1):
        sample_x = from_node.x + i * dx
        sample_y = from_node.y + i * dy
        sample_z = from_node.z + i * dz
        if check_collision_point_3d((sample_x, sample_y, sample_z), obstacles, safe_distance):
            return True
    return False

def remove_redundant_points_3d(path, tolerance=1e-5):
    """ Remove redundant points in 3D path (similar logic to 2D) """
    if not path or len(path) < 3: return path
    simplified = [path[0]]
    for i in range(1, len(path) - 1):
        prev_pt = np.array(simplified[-1])
        curr_pt = np.array(path[i])
        next_pt = np.array(path[i+1])
        if np.allclose(curr_pt, prev_pt, atol=tolerance): continue
        vec1 = curr_pt - prev_pt
        vec2 = next_pt - curr_pt
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 > tolerance and norm2 > tolerance:
            # Check for collinearity using dot product (cosine close to 1 or -1)
            cos_angle = np.dot(vec1, vec2) / (norm1 * norm2)
            if abs(abs(cos_angle) - 1.0) < tolerance: # Check if angle is 0 or 180 degrees
                 # Check if direction is the same (dot product > 0)
                 if np.dot(vec1, vec2) > 0:
                      continue # Skip middle point if collinear and same direction
        simplified.append(path[i])
    if not np.allclose(simplified[-1], path[-1], atol=tolerance):
        simplified.append(path[-1])
    return simplified


def RRT3D(start_point, goal_point, start_zone, goal_zone, obstacles,
          iterations=5000, step_size=10.0, goal_tolerance=10.0, # Adjusted defaults
          safe_distance=1.0, use_line_collision=True): # Use line collision by default
    """ Basic RRT Algorithm in 3D """
    start_node = Node3D(start_point[0], start_point[1], start_point[2])
    goal_node = Node3D(goal_point[0], goal_point[1], goal_point[2])
    nodes = [start_node]
    iteration_count = 0

    # Get bounds from zones
    min_x = min(start_zone[0], goal_zone[0])
    min_y = min(start_zone[1], goal_zone[1])
    min_z = min(start_zone[2], goal_zone[2])
    max_x = max(start_zone[3], goal_zone[3])
    max_y = max(start_zone[4], goal_zone[4])
    max_z = max(start_zone[5], goal_zone[5])

    start_time = time.time()

    for i in range(iterations):
        iteration_count += 1
        # 1. Sample
        # Simple goal bias
        if random.random() < 0.1:
             rand_point = goal_point
        else:
             rand_point = sample_envir_3d(min_x, max_x, min_y, max_y, min_z, max_z)

        # 2. Find nearest node in the tree
        nearest_node = None
        min_dist_sq = float('inf')
        for node in nodes:
            dist_sq = (node.x - rand_point[0])**2 + (node.y - rand_point[1])**2 + (node.z - rand_point[2])**2
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                nearest_node = node

        if not nearest_node: continue

        # 3. Steer
        new_point = steer_3d(nearest_node, rand_point, step_size)

        # 4. Collision Check
        collision = False
        if use_line_collision:
            collision = check_collision_line_3d(nearest_node, new_point, obstacles, safe_distance)
        else:
            collision = check_collision_point_3d(new_point, obstacles, safe_distance)

        if not collision:
            # 5. Add node
            new_node = Node3D(new_point[0], new_point[1], new_point[2])
            new_node.parent = nearest_node
            nodes.append(new_node)

            # 6. Check goal
            if distance_nodes_3d(new_node, goal_node) <= goal_tolerance:
                # Check final connection to goal
                if not check_collision_line_3d(new_node, goal_point, obstacles, safe_distance):
                    print(f"RRT3D: Goal reached after {iteration_count} iterations.")
                    goal_node.parent = new_node
                    path = []
                    current = goal_node
                    while current:
                        path.append((current.x, current.y, current.z))
                        current = current.parent
                    path = path[::-1]
                    path = remove_redundant_points_3d(path) # Simplify path
                    total_time = time.time() - start_time
                    return total_time, path, True, iteration_count
                # else:
                #     print("RRT3D: Near goal, but final connection blocked.")

    # Failed to reach goal
    print(f"RRT3D: Failed to reach goal within {iterations} iterations.")
    total_time = time.time() - start_time
    # Find path to nearest node as fallback
    nearest_to_goal = None
    min_dist_sq = float('inf')
    for node in nodes:
         dist_sq = (node.x - goal_point[0])**2 + (node.y - goal_point[1])**2 + (node.z - goal_point[2])**2
         if dist_sq < min_dist_sq:
              min_dist_sq = dist_sq
              nearest_to_goal = node
    path = []
    if nearest_to_goal:
         current = nearest_to_goal
         while current:
              path.append((current.x, current.y, current.z))
              current = current.parent
         path = path[::-1]
         path = remove_redundant_points_3d(path)

    return total_time, path, False, iteration_count