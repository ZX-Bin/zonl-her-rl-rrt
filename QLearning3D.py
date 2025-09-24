# QLearning3D.py

import numpy as np
from scipy.spatial import distance
import random
from collections import Counter
from math import pi
from sklearn.preprocessing import MinMaxScaler
# from RRT import * # 原始导入，将被下面的导入替换
import json
# from RRT_UR10e import * # 这个是用于机器人臂的，在 main3D.py 中未使用

# --- 明确导入 RRT3D ---
try:
    from RRT3D import RRT3D # 假设 RRT3D 函数在 RRT3D.py 文件中
    print("信息：QLearning3D 成功导入 RRT3D。")
except ImportError:
    print("错误：QLearning3D 无法从 RRT3D.py 导入 RRT3D 函数。")
    # 可以选择退出或抛出异常
    # import sys
    # sys.exit()
# --- 结束导入修改 ---

# --- KD-Tree 相关函数 ---
def collect_medians_of_splits(data, max_depth, depth=1, medians=None):
    """递归计算 XY 平面的中位数用于 KD-Tree 划分"""
    if medians is None: medians = []
    if depth > max_depth or len(data) <= 1: return medians

    # 根据当前深度选择划分轴 (0 for x, 1 for y) - 这里简化为总是先 x 后 y
    axis = (depth - 1) % 2 # 0 for x, 1 for y

    # 按当前轴排序
    # data_sorted = sorted(data, key=lambda p: p[axis]) # 这可能较慢
    try:
        data_array = np.array(data)
        if data_array.ndim != 2 or data_array.shape[1] < 2: # 至少需要 x, y
             # print(f"警告：collect_medians_of_splits 收到无效数据形状 {data_array.shape} 在深度 {depth}。")
             return medians
        median_val = np.median(data_array[:, axis])
        medians.append(median_val)

        # 分割数据
        left_group = data_array[data_array[:, axis] <= median_val]
        right_group = data_array[data_array[:, axis] > median_val]

        # 递归调用，切换轴
        collect_medians_of_splits(left_group.tolist(), max_depth, depth + 1, medians)
        collect_medians_of_splits(right_group.tolist(), max_depth, depth + 1, medians)
    except IndexError:
         # print(f"警告：在深度 {depth} 处理数据时发生索引错误。可能是数据维度问题。")
         return medians # 返回当前找到的中位数

    return medians

def collect_medians_z(data, max_depth, depth=1, medians_z=None):
    """递归计算 Z 轴的中位数"""
    if medians_z is None: medians_z = []
    if depth > max_depth or len(data) <= 1: return medians_z

    try:
        data_array = np.array(data)
        if data_array.ndim != 2 or data_array.shape[1] < 3: # 需要 z 坐标
            # print(f"警告：collect_medians_z 收到无效数据形状 {data_array.shape} 在深度 {depth}。")
            return medians_z
        z_values = data_array[:, 2]
        if len(z_values) == 0: return medians_z # 防止空数组
        median_z = np.median(z_values)
        medians_z.append(median_z)

        # 分割数据
        left_group = data_array[data_array[:, 2] <= median_z]
        right_group = data_array[data_array[:, 2] > median_z]

        # 递归调用
        collect_medians_z(left_group.tolist(), max_depth, depth + 1, medians_z)
        collect_medians_z(right_group.tolist(), max_depth, depth + 1, medians_z)
    except IndexError:
         # print(f"警告：在深度 {depth} 处理 Z 轴数据时发生索引错误。")
         return medians_z

    return medians_z

def all_medians(data, max_depth2D, max_depth3D):
    """计算 XY 和 Z 方向的所有中位数"""
    m1 = collect_medians_of_splits(data, max_depth2D, depth=1, medians=None)
    m2 = collect_medians_z(data, max_depth3D, depth=1, medians_z=None)
    return m1 + m2

# --- 区域检测与创建 ---
def detect_zone(point, medians, depth):
    """根据 XY 中位数确定点所在的 2D 区域索引 (与 QLearning2D.py 相同)"""
    # (代码与 QLearning2D.py 中的 detect_zone 相同)
    if depth == 2:
        if point[0]>medians[0]:
                if point[1]>medians[2]: Zg=3
                else: Zg=2
        else:
                if point[1]>medians[1]: Zg=1
                else: Zg=0
        return Zg
    if depth == 3:
        if point[0]>medians[0]:
            if point[1]> medians[4]:
                if point[0]>medians[6]: Zg=7
                else: Zg=5
            else:
                if point[0]>medians[5]: Zg=6
                else: Zg=4
        else:
            if point[1]>medians[1]:
                if point[0]>medians[3]: Zg=3
                else: Zg=1
            else:
                if point[0]>medians[2]: Zg=2
                else: Zg=0
        return Zg
    if depth == 4:
        Zg=-1
        if point[0]>medians[0]: # Right
            if point[1]> medians[8]: # Right-Top half based on Y
                if point[0]>medians[12]: # Right-Top-Right based on X
                    if point[1]>medians[14]: Zg=15 # R-T-R-T
                    else: Zg=14 # R-T-R-B
                else: # Right-Top-Left based on X
                    if point[1]>medians[13]: Zg=11 # R-T-L-T
                    else: Zg=10 # R-T-L-B
            else: # Right-Bottom half based on Y
                if point[0]>medians[9]: # Right-Bottom-Right based on X
                    if point[1]>medians[11]: Zg=13 # R-B-R-T
                    else: Zg=12 # R-B-R-B
                else: # Right-Bottom-Left based on X
                    if point[1]>medians[10]: Zg=9 # R-B-L-T
                    else: Zg=8 # R-B-L-B
        else: # Left
            if point[1]> medians[1]: # Left-Top half based on Y
                if point[0]>medians[5]: # Left-Top-Right based on X
                    if point[1]>medians[7]: Zg=7 # L-T-R-T
                    else: Zg=6 # L-T-R-B
                else: # Left-Top-Left based on X
                    if point[1]>medians[6]: Zg=3 # L-T-L-T
                    else: Zg=2 # L-T-L-B
            else: # Left-Bottom half based on Y
                if point[0]>medians[2]: # Left-Bottom-Right based on X
                    if point[1]>medians[4]: Zg=5 # L-B-R-T
                    else: Zg=4 # L-B-R-B
                else: # Left-Bottom-Left based on X
                    if point[1]>medians[3]: Zg=1 # L-B-L-T
                    else: Zg=0 # L-B-L-B
        if Zg == -1: print(f"警告：点 {point} 未能分配到 depth=4 的区域。")
        return Zg
    # Add handling for other depths if needed
    print(f"警告：detect_zone 不支持深度 {depth}")
    return None


def Final_zone(point, medians_XY, mediansZ, depth2D, depthZ):
    """确定点所在的最终 3D 区域索引"""
    Z2d = detect_zone(point, medians_XY, depth2D)
    if Z2d is None: return None # 如果 2D 区域无效

    num_zones_2d = 2**depth2D
    z_level = 0 # 默认在最底层

    # 根据 Z 轴中位数确定层级
    if depthZ == 1:
        if len(mediansZ) < 1: return None # 需要至少一个 Z 中位数
        if point[2] > mediansZ[0]:
            z_level = 1
    elif depthZ == 2:
        if len(mediansZ) < 3: return None # 需要三个 Z 中位数
        # 假设 mediansZ 顺序是 [median_all, median_bottom_half, median_top_half]
        # 或者按照递归顺序 [median_all, median_left(bottom), median_right(top)]
        # 这里的逻辑需要与 collect_medians_z 的递归顺序匹配
        # 假设顺序是 [median_all, median_bottom, median_top]
        if point[2] <= mediansZ[0]: # 下半部分
            if point[2] > mediansZ[1]: # 下半部分的上面 -> level 1
                 z_level = 1
            else: # 下半部分的下面 -> level 0
                 z_level = 0
        else: # 上半部分
            if point[2] > mediansZ[2]: # 上半部分的上面 -> level 3
                 z_level = 3
            else: # 上半部分的下面 -> level 2
                 z_level = 2
    # 可以为更高的 depthZ 添加逻辑

    # 计算最终 3D 区域索引
    final_zone_index = Z2d + z_level * num_zones_2d
    return final_zone_index

def create_zone(data, max_depth2D, max_depth3D, boundry):
    """创建 3D 区域的边界框 [x0,y0,z0, x1,y1,z1]"""
    # 注意：这个函数的实现非常硬编码，只适用于特定的 depth2D 和 depthZ 组合。
    # 它直接使用索引访问 all_medians 的结果，这假设了 collect_medians_* 的固定递归顺序。
    # 对于 depth2D=2, depthZ=1 (8个区域) 的情况：
    medians = all_medians(data, max_depth2D, max_depth3D)
    if max_depth2D == 2 and max_depth3D == 1:
        if len(medians) < 4: # 需要 3 个 XY 中位数 + 1 个 Z 中位数
            print("错误：计算出的中位数数量不足 (需要 4 个)。")
            return []
        # medians 顺序假定为 [x_all, y_left, y_right, z_all]
        mX, mYL, mYR, mZ = medians[0], medians[1], medians[2], medians[3]
        Z0=[0,   0,   0,  mX, mYL, mZ]
        Z1=[0, mYL,   0,  mX, boundry, mZ]
        Z2=[mX,  0,   0, boundry, mYR, mZ]
        Z3=[mX, mYR,  0, boundry, boundry, mZ]
        Z4=[0,   0,  mZ,  mX, mYL, boundry]
        Z5=[0, mYL,  mZ,  mX, boundry, boundry]
        Z6=[mX,  0,  mZ, boundry, mYR, boundry]
        Z7=[mX, mYR, mZ, boundry, boundry, boundry]
        zones = [Z0, Z1, Z2, Z3, Z4, Z5, Z6, Z7]
        return zones
    # 可以为其他 depth 组合添加硬编码的区域定义，但这非常不灵活
    elif max_depth2D == 3 and max_depth3D == 1: # 8 * 2 = 16 区域
         if len(medians) < 8: # 7 XY + 1 Z
              print("错误: depth2D=3, depthZ=1 需要 8 个中位数。")
              return []
         # ... 实现 16 个区域的边界 ...
         print("警告: create_zone 尚未为 depth2D=3, depthZ=1 完全实现。")
         return [] # 返回空列表表示未实现
    elif max_depth2D == 4 and max_depth3D == 1: # 16 * 2 = 32 区域
         if len(medians) < 16: # 15 XY + 1 Z
              print("错误: depth2D=4, depthZ=1 需要 16 个中位数。")
              return []
         # ... 实现 32 个区域的边界 ...
         print("警告: create_zone 尚未为 depth2D=4, depthZ=1 完全实现。")
         return []
    elif max_depth2D == 2 and max_depth3D == 2: # 4 * 4 = 16 区域
         if len(medians) < 6: # 3 XY + 3 Z
              print("错误: depth2D=2, depthZ=2 需要 6 个中位数。")
              return []
         # ... 实现 16 个区域的边界 ...
         print("警告: create_zone 尚未为 depth2D=2, depthZ=2 完全实现。")
         return []
    else:
        print(f"错误：create_zone 不支持 depth2D={max_depth2D}, depthZ={max_depth3D} 的组合。")
        return []


# --- 邻接矩阵与连通性 ---
def get_adjacency_matrix(zones, depth2D):
    """创建基于几何邻接的初始矩阵 (硬编码实现)"""
    num_zones_2d = 2**depth2D
    num_levels_z = len(zones) // num_zones_2d
    num_total_zones = len(zones)

    adjacency_matrix = np.zeros((num_total_zones, num_total_zones), dtype=int)

    # 1. 水平邻接 (XY平面内)
    for level in range(num_levels_z):
        offset = level * num_zones_2d
        # --- 复制 QLearning2D.py 中 get_adjacency_matrix 的逻辑 ---
        # 注意：这里的 zones[i] 引用的是 3D 边界，但判断逻辑基于 2D 索引和假设
        if depth2D == 2:
            adj_2d = np.zeros((4,4), dtype=int)
            adj_2d[0,1]=1; adj_2d[1,0]=1
            adj_2d[2,3]=1; adj_2d[3,2]=1
            adj_2d[0,2]=1; adj_2d[2,0]=1
            adj_2d[1,3]=1; adj_2d[3,1]=1
            # 假设 Z1 和 Z3 是基于 Y 中位数分割的
            # 需要检查 zones 定义以确认哪个 Y 中位数更高
            # 硬编码假设：如果 Z1 的 y_min > Z3 的 y_min
            # if zones[offset+1][1] > zones[offset+3][1]: # 比较 y_min
            #     adj_2d[0,3]=1; adj_2d[3,0]=1
            # else:
            #     adj_2d[1,2]=1; adj_2d[2,1]=1
            # 简化：假设对角总是可连接（如果边界检查会修正）
            adj_2d[0,3]=1; adj_2d[3,0]=1
            adj_2d[1,2]=1; adj_2d[2,1]=1
            adjacency_matrix[offset:offset+4, offset:offset+4] = adj_2d

        elif depth2D == 3:
            adj_2d = np.zeros((8,8), dtype=int)
            for i in range(6): adj_2d[i,i+2]=1; adj_2d[i+2,i]=1
            for i in range(0,7,2): adj_2d[i,i+1]=1; adj_2d[i+1,i]=1
            # 简化对角连接
            adj_2d[0,3]=1; adj_2d[3,0]=1
            adj_2d[1,2]=1; adj_2d[2,1]=1
            adj_2d[4,7]=1; adj_2d[7,4]=1
            adj_2d[5,6]=1; adj_2d[6,5]=1
            adj_2d[3,4]=1; adj_2d[4,3]=1
            adj_2d[2,5]=1; adj_2d[5,2]=1
            adjacency_matrix[offset:offset+8, offset:offset+8] = adj_2d

        elif depth2D == 4:
            adj_2d = np.zeros((16,16), dtype=int)
            for i in range(12): adj_2d[i,i+4]=1; adj_2d[i+4,i]=1
            for i in range(0,16,4):
                adj_2d[i,i+1]=1; adj_2d[i+1,i]=1
                adj_2d[i+1,i+2]=1; adj_2d[i+2,i+1]=1
                adj_2d[i+2,i+3]=1; adj_2d[i+3,i+2]=1
            # 简化对角连接
            adj_2d[0,5]=1; adj_2d[5,0]=1; adj_2d[1,4]=1; adj_2d[4,1]=1
            adj_2d[2,7]=1; adj_2d[7,2]=1; adj_2d[3,6]=1; adj_2d[6,3]=1
            adj_2d[1,6]=1; adj_2d[6,1]=1; adj_2d[2,5]=1; adj_2d[5,2]=1
            adj_2d[8,13]=1; adj_2d[13,8]=1; adj_2d[9,12]=1; adj_2d[12,9]=1
            adj_2d[10,15]=1; adj_2d[15,10]=1; adj_2d[11,14]=1; adj_2d[14,11]=1
            adj_2d[9,14]=1; adj_2d[14,9]=1; adj_2d[10,13]=1; adj_2d[13,10]=1
            adj_2d[8,5]=1; adj_2d[5,8]=1; adj_2d[9,4]=1; adj_2d[4,9]=1
            adj_2d[6,9]=1; adj_2d[9,6]=1; adj_2d[5,10]=1; adj_2d[10,5]=1
            adj_2d[7,10]=1; adj_2d[10,7]=1; adj_2d[6,11]=1; adj_2d[11,6]=1
            adjacency_matrix[offset:offset+16, offset:offset+16] = adj_2d
        else:
             print(f"错误：get_adjacency_matrix 不支持 depth2D={depth2D}")
             return None

    # 2. Vertikale Nachbarschaft (entlang der Z-Achse)
    if num_levels_z > 1:
        for i in range(num_total_zones - num_zones_2d):
            # Zone i ist mit Zone i + num_zones_2d verbunden (darüber)
            adjacency_matrix[i, i + num_zones_2d] = 1
            adjacency_matrix[i + num_zones_2d, i] = 1

    return adjacency_matrix

# --- ZoneConnectivity und Hilfsfunktionen (für Punkt-Hindernisse) ---
# Diese Funktionen prüfen die Erreichbarkeit zwischen Zonen basierend auf Punkt-Hindernissen.
# Sie werden in main3D.py standardmäßig NICHT verwendet (auskommentiert).
def ZoneConnectivity(zones, obstacle_points, adjacency_matrix, gammaC):
    """Aktualisiert die Adjazenzmatrix basierend auf Hindernisblockaden (Punkte)."""
    num_zones = len(zones)
    for i in range(num_zones):
        for j in range(i + 1, num_zones): # Nur obere Dreiecksmatrix prüfen
            if adjacency_matrix[i, j] == 1:
                # print(f"Prüfe Verbindung: Zone {i} und Zone {j}")
                if not is_accessible(zones[i], zones[j], obstacle_points, gammaC):
                    # print(f"  Verbindung zwischen Zone {i} und {j} blockiert.")
                    adjacency_matrix[i, j] = 0
                    adjacency_matrix[j, i] = 0
    return adjacency_matrix

def is_accessible(zone_i, zone_j, obstacles, gamma_C, delta=1.0):
    """Prüft, ob zwischen Zone i und j ein Spalt >= gamma_C existiert."""
    common_border_points = get_common_border_points_3D(zone_i, zone_j, obstacles, delta)
    # print(f"  Gefundene Hindernispunkte an Grenze: {len(common_border_points)}")
    if len(common_border_points) < 2: # Weniger als 2 Punkte -> immer erreichbar
        return True

    # Sortiere Punkte entlang einer Achse der gemeinsamen Grenze, um Lücken zu finden
    # Dies ist eine Vereinfachung. Eine korrekte 3D-Lückenprüfung ist komplexer.
    # Wir sortieren hier einfach mal nach X, dann Y, dann Z.
    common_border_points.sort(key=lambda p: (p[0], p[1], p[2]))

    max_gap = 0
    for k in range(len(common_border_points) - 1):
        # Berechne euklidischen Abstand zwischen sortierten Punkten
        gap = np.linalg.norm(np.array(common_border_points[k]) - np.array(common_border_points[k+1]))
        if gap > max_gap:
            max_gap = gap

    # print(f"  Maximaler Spalt gefunden: {max_gap:.2f}, Benötigt: {gamma_C}")
    return max_gap >= gamma_C

def get_common_border_points_3D(zone_i, zone_j, obstacles, delta):
    """Findet Hindernispunkte nahe der gemeinsamen Grenze."""
    common_points = []
    # Prüfe alle 6 möglichen gemeinsamen Flächen
    # X-Fläche
    if abs(zone_i[3] - zone_j[0]) < 1e-6: # zone_i rechts von zone_j
        cx = zone_i[3]
        ymin = max(zone_i[1], zone_j[1]); ymax = min(zone_i[4], zone_j[4])
        zmin = max(zone_i[2], zone_j[2]); zmax = min(zone_i[5], zone_j[5])
        for x, y, z in obstacles:
            if abs(x - cx) <= delta and ymin <= y <= ymax and zmin <= z <= zmax:
                common_points.append((x, y, z))
    elif abs(zone_i[0] - zone_j[3]) < 1e-6: # zone_i links von zone_j
        cx = zone_i[0]
        ymin = max(zone_i[1], zone_j[1]); ymax = min(zone_i[4], zone_j[4])
        zmin = max(zone_i[2], zone_j[2]); zmax = min(zone_i[5], zone_j[5])
        for x, y, z in obstacles:
            if abs(x - cx) <= delta and ymin <= y <= ymax and zmin <= z <= zmax:
                common_points.append((x, y, z))
    # Y-Fläche
    if abs(zone_i[4] - zone_j[1]) < 1e-6: # zone_i vor zone_j
        cy = zone_i[4]
        xmin = max(zone_i[0], zone_j[0]); xmax = min(zone_i[3], zone_j[3])
        zmin = max(zone_i[2], zone_j[2]); zmax = min(zone_i[5], zone_j[5])
        for x, y, z in obstacles:
            if abs(y - cy) <= delta and xmin <= x <= xmax and zmin <= z <= zmax:
                common_points.append((x, y, z))
    elif abs(zone_i[1] - zone_j[4]) < 1e-6: # zone_i hinter zone_j
        cy = zone_i[1]
        xmin = max(zone_i[0], zone_j[0]); xmax = min(zone_i[3], zone_j[3])
        zmin = max(zone_i[2], zone_j[2]); zmax = min(zone_i[5], zone_j[5])
        for x, y, z in obstacles:
            if abs(y - cy) <= delta and xmin <= x <= xmax and zmin <= z <= zmax:
                common_points.append((x, y, z))
    # Z-Fläche
    if abs(zone_i[5] - zone_j[2]) < 1e-6: # zone_i über zone_j
        cz = zone_i[5]
        xmin = max(zone_i[0], zone_j[0]); xmax = min(zone_i[3], zone_j[3])
        ymin = max(zone_i[1], zone_j[1]); ymax = min(zone_i[4], zone_j[4])
        for x, y, z in obstacles:
            if abs(z - cz) <= delta and xmin <= x <= xmax and ymin <= y <= ymax:
                common_points.append((x, y, z))
    elif abs(zone_i[2] - zone_j[5]) < 1e-6: # zone_i unter zone_j
        cz = zone_i[2]
        xmin = max(zone_i[0], zone_j[0]); xmax = min(zone_i[3], zone_j[3])
        ymin = max(zone_i[1], zone_j[1]); ymax = min(zone_i[4], zone_j[4])
        for x, y, z in obstacles:
            if abs(z - cz) <= delta and xmin <= x <= xmax and ymin <= y <= ymax:
                common_points.append((x, y, z))

    return common_points

# --- Dichte, Distanz, Belohnung ---
def distances(zones, goal, normalized=True):
    """Berechnet Distanzen der Zonenzentren zum Ziel."""
    distances_list = []
    for zone in zones:
        # Zone ist [x0, y0, z0, x1, y1, z1]
        center_x = (zone[0] + zone[3]) / 2
        center_y = (zone[1] + zone[4]) / 2
        center_z = (zone[2] + zone[5]) / 2
        dist = distance.euclidean(goal, [center_x, center_y, center_z])
        distances_list.append(dist)

    if normalized and distances_list:
        max_dist = max(distances_list)
        if max_dist > 0:
             distances_list = [d / max_dist for d in distances_list]
        else: # Alle Distanzen sind 0 (Start=Ziel?)
             distances_list = [0.0] * len(distances_list)

    return distances_list

def get_DofZ(data, medians_XY, mediansZ, depth2D, depthZ, zones):
    """Berechnet die Hindernisdichte pro Zone."""
    num_total_zones = len(zones)
    zone_counts = Counter()
    # Zähle, wie viele Hindernispunkte in jede Zone fallen
    for point in data:
        zone_index = Final_zone(point, medians_XY, mediansZ, depth2D, depthZ)
        if zone_index is not None and 0 <= zone_index < num_total_zones:
            zone_counts[zone_index] += 1
        # else:
        #     print(f"Warnung: Hindernispunkt {point} konnte keiner Zone zugeordnet werden.")

    DZ = []
    for i in range(num_total_zones):
        zone = zones[i]
        volume = abs(zone[3] - zone[0]) * abs(zone[4] - zone[1]) * abs(zone[5] - zone[2])
        count = zone_counts[i]
        if volume > 1e-9: # Vermeide Division durch Null
            # Die Formel 10 * count * pi / volume ist ungewöhnlich für Dichte.
            # Normalerweise ist Dichte = count / volume. Wir behalten die Originalformel bei.
            density = 10 * count * pi / volume
        else:
            density = 0.0 # Oder float('inf') wenn Zonenvolumen 0 ist und Punkte enthält?
        DZ.append(density)

    # Normalisiere die Dichten auf [0, 1]
    scaler = MinMaxScaler()
    DZ_normalized = scaler.fit_transform(np.array(DZ).reshape(-1, 1)).flatten()
    return DZ_normalized

def setReward(adjacency_matrix, DZ_normalized, dist_normalized, depth2D):
    """Setzt die Belohnungen für Zustandsübergänge basierend auf Dichte und Distanz."""
    num_zones = adjacency_matrix.shape[0]
    allStateActions = np.full((num_zones, num_zones), -1000.0, dtype=float) # Basis-Negativbelohnung

    # Gewichte für Dichte und Distanz (können angepasst werden)
    w_dz = 10.0 # Gewicht für Dichtestrafe
    w_dist = 0.5 # Gewicht für Distanzstrafe

    for i in range(num_zones):
        for j in range(num_zones):
            if adjacency_matrix[i, j] == 1: # Wenn Übergang von i nach j möglich ist
                # Belohnung = -(Gewicht_Dichte * Dichte_Zielzone + Gewicht_Distanz * Distanz_Zielzone)
                # Je höher Dichte/Distanz der Zielzone, desto negativer die Belohnung
                reward = -(w_dz * DZ_normalized[j] + w_dist * dist_normalized[j])
                allStateActions[i, j] = reward
            # else: Belohnung bleibt -1000.0

    return allStateActions

# --- Q-Learning Kernlogik ---
def environment(allstateActions, state, newstate, goal_zone):
    """Definiert die Belohnung für einen Schritt von state nach newstate."""
    base_reward = allstateActions[state, newstate]

    if base_reward <= -999.0: # Wenn Übergang ungültig ist
        return newstate, -1000.0 # Hohe Strafe

    # Wenn der neue Zustand die Zielzone ist
    if newstate == goal_zone:
        return newstate, +100.0 # Hohe positive Belohnung

    # Für gültige Übergänge, die nicht das Ziel sind:
    # Verwende die in setReward berechnete Belohnung (die bereits negativ ist)
    # Man könnte hier noch eine kleine Schrittstrafe hinzufügen
    step_penalty = 0.1
    return newstate, base_reward - step_penalty

def choose_random_index_non_zero(matrix_row):
    """Wählt zufällig einen Index aus, wo der Wert nicht 0 ist."""
    non_zero_indices = np.where(matrix_row != 0)[0]
    if len(non_zero_indices) == 0:
        # Fallback: Wenn alle maximalen Q-Werte 0 sind (sollte selten vorkommen)
        # Wähle irgendeinen zufälligen Index (oder den ersten)
        return 0 # Oder random.randint(0, len(matrix_row)-1)
    return np.random.choice(non_zero_indices)

def policyImprovementUsing(Q):
    """Verbessert die Policy basierend auf den aktuellen Q-Werten (greedy)."""
    numStates = Q.shape[0]
    policy = np.zeros(numStates, dtype=int) # Policy speichert den Index der besten Aktion
    for s in range(numStates):
        q_values_for_state = Q[s, :]
        max_q_value = np.max(q_values_for_state)

        # Finde alle Aktionen (nächsten Zustände), die den maximalen Q-Wert haben
        best_action_indices = np.where(q_values_for_state == max_q_value)[0]

        if len(best_action_indices) == 0:
            # Sollte nicht passieren, wenn Q initialisiert ist. Fallback: zufällige Aktion?
            policy[s] = random.randint(0, numStates - 1)
        else:
            # Wähle zufällig eine der besten Aktionen (falls mehrere existieren)
            policy[s] = np.random.choice(best_action_indices)
    return policy

def train(depth2D, episodes, alpha, gamma, epsilon, allStateActions, goal):
    """Führt das Q-Learning Training durch."""
    # Bestimme die Gesamtzahl der Zustände (Zonen) basierend auf depth2D und depthZ
    # Annahme: depthZ ist implizit aus der Länge von allStateActions ableitbar
    num_states = allStateActions.shape[0]
    print(f"Training für {num_states} Zustände...")

    Q = np.zeros((num_states, num_states)) # Q-Tabelle initialisieren
    policy = np.zeros(num_states, dtype=int) # Policy initialisieren (z.B. zufällig)
    for i in range(num_states):
        # Initialisiere Policy z.B. mit zufälliger gültiger Aktion, falls vorhanden
        possible_next_states = np.where(allStateActions[i, :] > -999.0)[0]
        if len(possible_next_states) > 0:
            policy[i] = random.choice(possible_next_states)
        else:
            policy[i] = i # Bleibe im Zustand, wenn keine Aktion möglich ist

    Reward_log = [] # Zum Protokollieren der Episodenbelohnungen

    for episode in range(episodes):
        # Wähle einen zufälligen Startzustand für die Episode
        state = random.randint(0, num_states - 1)
        episode_reward = 0
        steps = 0
        max_steps_per_episode = num_states * 2 # Verhindert Endlosschleifen

        while state != goal and steps < max_steps_per_episode:
            # Epsilon-Greedy Aktionenauswahl
            if random.random() > epsilon:
                # Ausnutzen: Wähle die beste Aktion gemäß aktueller Policy
                action = policy[state]
            else:
                # Erkunden: Wähle eine zufällige *gültige* Aktion
                possible_actions = np.where(allStateActions[state, :] > -999.0)[0]
                if len(possible_actions) > 0:
                    action = random.choice(possible_actions)
                else:
                    action = state # Keine gültige Aktion möglich

            # Führe die Aktion aus und erhalte Belohnung und nächsten Zustand
            # In diesem Fall ist die Aktion = der nächste Zustand
            next_state, reward = environment(allStateActions, state, action, goal)

            # Q-Wert Update (Standard Q-Learning Formel)
            current_q = Q[state, action]
            max_next_q = np.max(Q[next_state, :]) # Q-Wert der besten Aktion im nächsten Zustand
            new_q = current_q + alpha * (reward + gamma * max_next_q - current_q)
            Q[state, action] = new_q

            episode_reward += reward
            state = next_state # Gehe zum nächsten Zustand
            steps += 1

        Reward_log.append(episode_reward) # Logge die Gesamtbelohnung der Episode

        # Optional: Policy nach jeder Episode verbessern (oder seltener)
        if (episode + 1) % 10 == 0: # Verbessere Policy alle 10 Episoden
             policy = policyImprovementUsing(Q)

        # Optional: Fortschritt drucken
        if (episode + 1) % 100 == 0:
            print(f"  Episode {episode + 1}/{episodes} abgeschlossen. Akkumulierte Belohnung: {episode_reward:.2f}")

    # Finale Policy nach dem Training
    final_policy = policyImprovementUsing(Q)

    # Optional: Belohnungsverlauf speichern
    try:
        with open("qlearning3d_reward_log.csv", mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "TotalReward"])
            for i, r in enumerate(Reward_log):
                writer.writerow([i + 1, r])
        print("Belohnungsverlauf in 'qlearning3d_reward_log.csv' gespeichert.")
    except Exception as e:
        print(f"Fehler beim Speichern des Belohnungsverlaufs: {e}")


    return Q, final_policy # Gebe die finale Policy zurück

def get_final_policy(depth2D, Q, policy):
    """Extrahiert die endgültige gierige Policy aus der Q-Tabelle."""
    # Diese Funktion ist identisch zu policyImprovementUsing,
    # wird aber typischerweise nach dem Training aufgerufen.
    return policyImprovementUsing(Q)

# --- Unterzielgenerierung (für Punkt-Hindernisse) ---
def is_point_too_close_to_obstacles(point, obstacle_list, min_distance):
    """Prüft, ob ein 3D-Punkt zu nahe an einem Punkt-Hindernis ist."""
    # Annahme: obstacle_list enthält [x, y, z] Koordinaten
    # Annahme: Hindernisse haben einen impliziten Radius (z.B. 1.0)
    obstacle_radius = 1.0
    for obs in obstacle_list:
        dist_sq = (point[0] - obs[0])**2 + (point[1] - obs[1])**2 + (point[2] - obs[2])**2
        # Prüfe gegen die Summe der Radien (Roboter + Hindernis + Mindestabstand)
        # Hier vereinfacht: Distanz < Hindernisradius + Mindestabstand
        if dist_sq < (obstacle_radius + min_distance)**2:
            return True
    return False

def generate_safe_sub_goals(Z_next, obstacle_list, goal, m, min_distance=5, greedy=True):
    """Generiert sichere Unterziele in einer 3D-Zone (für Punkt-Hindernisse)."""
    safe_sub_goals = []
    attempts = 0
    max_attempts = m * 10 # Mehr Versuche erlauben

    # Zone ist [x0, y0, z0, x1, y1, z1]
    xmin, ymin, zmin = Z_next[0], Z_next[1], Z_next[2]
    xmax, ymax, zmax = Z_next[3], Z_next[4], Z_next[5]

    while len(safe_sub_goals) < m and attempts < max_attempts:
        candidate_point = (
            random.uniform(xmin, xmax),
            random.uniform(ymin, ymax),
            random.uniform(zmin, zmax)
        )
        # Prüfe Kollision mit Punkt-Hindernissen
        if not is_point_too_close_to_obstacles(candidate_point, obstacle_list, min_distance):
            safe_sub_goals.append(candidate_point)
        attempts += 1

    if not safe_sub_goals:
        # Fallback: Zonenzentrum
        center_x = (xmin + xmax) / 2
        center_y = (ymin + ymax) / 2
        center_z = (zmin + zmax) / 2
        print(f"Warnung: Keine sicheren Unterziele gefunden, verwende Zentrum ({center_x:.1f}, {center_y:.1f}, {center_z:.1f})")
        return (center_x, center_y, center_z)

    if greedy:
        # Wähle das dem Ziel nächste Unterziel
        safe_sub_goals.sort(key=lambda p: distance.euclidean(p, goal))
        return safe_sub_goals[0]
    else:
        # Wähle ein zufälliges sicheres Unterziel
        return random.choice(safe_sub_goals)

# --- Simulation (für Punkt-Hindernisse) ---
def assign_obstacles_to_zone(data, xmin, ymin, zmin, xmax, ymax, zmax):
    """Weist Punkt-Hindernisse einer 3D-Zone zu."""
    obstacles_in_zone = []
    for x, y, z in data: # Annahme: data enthält [x, y, z]
        if xmin <= x <= xmax and ymin <= y <= ymax and zmin <= z <= zmax:
            obstacles_in_zone.append((x, y, z))
    return obstacles_in_zone

def simulate3D(zones, policy, data, start, startZone, goal, goalZone):
    """Simuliert die Pfadplanung in 3D mit Punkt-Hindernissen und RRT3D."""
    currZone = int(startZone)
    goalZone = int(goalZone)
    T = 0 # Gesamt RRT Zeit
    path_segments = [] # Liste von Pfadsegmenten
    safe_sub_goal_list = [start] # Liste der verwendeten Unterziele
    total_iteration_count = 0 # Gesamt RRT Iterationen

    max_sim_steps = len(zones) * 2
    sim_steps = 0

    current_pos = start

    while currZone != goalZone and sim_steps < max_sim_steps:
        if currZone < 0 or currZone >= len(policy):
             print(f"FEHLER: Ungültige Zone {currZone} in simulate3D.")
             return T, path_segments, 0, total_iteration_count # Fehlercode 0

        nextZone = int(policy[currZone])

        if nextZone < 0 or nextZone >= len(zones):
             print(f"FEHLER: Policy führt zu ungültiger Zone {nextZone}.")
             return T, path_segments, 0, total_iteration_count

        print(f"Simulate3D: Von Zone {currZone} nach Zone {nextZone}")

        # Bestimme Hindernisse für den aktuellen Schritt (vereinfacht: alle in beiden Zonen)
        xmin = min(zones[currZone][0], zones[nextZone][0])
        ymin = min(zones[currZone][1], zones[nextZone][1])
        zmin = min(zones[currZone][2], zones[nextZone][2])
        xmax = max(zones[currZone][3], zones[nextZone][3])
        ymax = max(zones[currZone][4], zones[nextZone][4])
        zmax = max(zones[currZone][5], zones[nextZone][5])
        obstacles_for_step = assign_obstacles_to_zone(data, xmin, ymin, zmin, xmax, ymax, zmax)

        # Generiere Unterziel
        if nextZone == goalZone:
            SubGoal = goal
            print("  Nächstes ist Zielzone, verwende globales Ziel.")
        else:
            SubGoal = generate_safe_sub_goals(zones[nextZone], obstacles_for_step, goal, m=10, min_distance=5, greedy=True)
            print(f"  Generiertes Unterziel: {np.array(SubGoal).round(2)}")
        safe_sub_goal_list.append(SubGoal)

        # Führe RRT3D aus
        # Annahme: RRT3D gibt (time, path, success, iterations) zurück
        try:
             episodetime, newPath, done, iteration_count = RRT3D(
                 current_pos, SubGoal, zones[currZone], zones[nextZone], obstacles_for_step,
                 iterations=5000, step_size=10.0, goal_tolerance=5.0 # Beispielparameter
             )
        except NameError:
             print("FEHLER: RRT3D Funktion nicht gefunden. Stellen Sie sicher, dass RRT3D.py importiert wurde.")
             return T, path_segments, 0, total_iteration_count
        except Exception as e:
             print(f"FEHLER während RRT3D Aufruf: {e}")
             return T, path_segments, 0, total_iteration_count


        T += episodetime
        total_iteration_count += iteration_count

        if not done:
            print(f"  FEHLER: RRT3D konnte Zone {currZone} nicht mit Unterziel in Zone {nextZone} verbinden.")
            return T, path_segments, 0, total_iteration_count # Rückgabe mit Fehlercode 0

        if newPath:
            path_segments.append(newPath) # Füge das Segment zur Liste hinzu

        # Update für nächsten Schritt
        current_pos = SubGoal # Das erreichte Unterziel ist der neue Startpunkt
        currZone = nextZone
        sim_steps += 1

    if sim_steps >= max_sim_steps and currZone != goalZone:
        print("FEHLER: Simulation hat maximale Schrittzahl erreicht.")
        return T, path_segments, 0, total_iteration_count

    # Wenn Zielzone erreicht wurde (oder Start == Ziel war)
    print("Simulate3D: Zielzone erreicht.")
    # Der letzte Schritt zum *exakten* Zielpunkt ist implizit im letzten RRT3D-Aufruf enthalten,
    # wenn nextZone == goalZone war.

    # Optional: Pfadsegmente in Datei speichern
    try:
        with open('path3D_segments.txt', 'w') as file:
            json.dump(path_segments, file)
        print("Pfadsegmente in 'path3D_segments.txt' gespeichert.")
    except Exception as e:
        print(f"Fehler beim Speichern der Pfadsegmente: {e}")

    # Rückgabe mit Erfolgscode 1
    return T, path_segments, 1, total_iteration_count

# --- Funktionen für Roboterarm (in main3D.py nicht direkt verwendet) ---
# def simulate3D_Robot(...):
#     # Diese Funktion scheint spezifisch für den UR10e zu sein und verwendet RRT3D_UR10e
#     # Sie wird in main3D.py nicht aufgerufen und kann vorerst ignoriert werden,
#     # es sei denn, Sie möchten sie später verwenden.
#     pass