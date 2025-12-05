import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Point, Polygon, LineString
from shapely import affinity


# ================================================
# 回転付き直方体（XY矩形）を生成
# ================================================
def create_box(center, length, width, yaw):
    """
    center  : (cx, cy)
    length  : 長さ(進行方向)
    width   : 幅(左右方向)
    yaw : 向き(rad)
    """

    cx, cy = center
    L = length
    W = width

    # 原点中心の長方形を作成
    rect = Polygon([
        (-L/2, -W/2),
        ( L/2, -W/2),
        ( L/2,  W/2),
        (-L/2,  W/2)
    ])

    # 回転
    rect = affinity.rotate(rect, yaw, origin=(0, 0), use_radians=True)

    # 平行移動
    rect = affinity.translate(rect, cx, cy)

    return rect


# ================================================
# 複数の直方体をまとめて作成
# ================================================
def make_obstacles(box_params):
    """
    box_params : [
        (center(x,y), length, width, yaw_deg),
        ...
    ]
    """
    obstacles = []
    for (center, L, W, yaw) in box_params:
        obstacles.append(create_box(center, L, W, yaw))
    return obstacles


# ================================================
# LiDAR レイキャスト → 点群生成
# ================================================
def simulate_lidar(
    pos=(0, 0),
    fov_deg=120,
    res_deg=1.0,
    max_range=50.0,
    obstacles=[]
    ):
    ox, oy = pos
    angles = np.deg2rad(np.arange(-fov_deg / 2, fov_deg / 2 + res_deg, res_deg))

    points = []

    for a in angles:
        dx = np.cos(a)
        dy = np.sin(a)

        ray = LineString([(ox, oy), (ox + dx * max_range, oy + dy * max_range)])

        nearest = None
        nearest_pt = None

        for poly in obstacles:
            inter = ray.intersection(poly)
            if inter.is_empty:
                continue

            # Pointの場合
            if isinstance(inter, Point):
                pts = [inter]
            # MultiPointの場合
            elif inter.geom_type == "MultiPoint":
                pts = list(inter.geoms)
            # LineStringの場合（辺と重なった場合）
            elif inter.geom_type == "LineString":
                # boundaryがMultiPointの場合はgeomsから座標取得
                if inter.boundary.geom_type == "MultiPoint":
                    pts = [Point(p.x, p.y) for p in inter.boundary.geoms]
                else:
                    pts = [Point(c) for c in inter.boundary.coords]
            # それ以外は無視
            else:
                continue

            # 手前の交点を選択
            for p in pts:
                d = np.hypot(p.x - ox, p.y - oy)
                if nearest is None or d < nearest:
                    nearest = d
                    nearest_pt = (p.x, p.y)

        # ノイズ付加
        if nearest_pt is not None:
            dist_noise = np.random.normal(0, 0.03)  # 距離ノイズ
            nearest_pt = (
                nearest_pt[0] + dist_noise * np.cos(a),
                nearest_pt[1] + dist_noise * np.sin(a)
            )
            points.append(nearest_pt)
        else:
            # 交点がない場合はmax_range先の座標を追加
            points.append((ox + dx * max_range, oy + dy * max_range))

    return np.array(points)



# ================================================
# matplotlib で描画
# ================================================
def draw_scene(obstacles, points, car_pos=(0, 0), car_poly=None, goal_pos=(0, 0), trajectory=None):
    fig, ax = plt.subplots(figsize=(8, 8))

    # 障害物の描画
    for poly in obstacles:
        x, y = poly.exterior.xy
        ax.fill(x, y, alpha=0.4, color="gray", edgecolor="black")

    # 点群の描画
    if len(points) > 0:
        ax.scatter(points[:, 0], points[:, 1], s=10, color="green", label="PointCloud")

    # 自車位置
    ax.scatter([car_pos[0]], [car_pos[1]], s=50, color="blue", label="Ego Vehicle")

    # ゴール位置
    ax.scatter([goal_pos[0]], [goal_pos[1]], s=50, color="red", label="Goal")

    # 自車ポリゴンの描画
    if car_poly is not None:
        x, y = car_poly.exterior.xy
        ax.fill(x, y, alpha=0.4, color="blue", edgecolor="black")

    # 軌跡の描画
    if trajectory is not None and len(trajectory) > 1:
        traj = np.array(trajectory)
        ax.plot(traj[:, 0], traj[:, 1], '-o', color="orange", label="Trajectory")

    # 表示設定
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.axis("equal")
    ax.legend()
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.title("2D LiDAR Simulation with Shapely")
    plt.show(block=True)

def draw_ego_veiw(points_ego):
    fig, ax = plt.subplots(figsize=(8, 8))

    # 点群の描画
    if len(points_ego) > 0:
        ax.scatter(points_ego[:, 0], points_ego[:, 1], s=10, color="green", label="PointCloud")
        ax.scatter(points_ego[0, 0], points_ego[0, 1], s=30, color="orange", label="First Point")

    # 自車位置
    ax.scatter([0], [0], s=50, color="blue", label="Ego Vehicle")

    # 表示設定
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.axis("equal")
    ax.legend()
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.title("Ego Vehicle View")
    plt.show(block=True)

# ================================================
# 点群を自車座標系に変換
# ================================================
def transform_points_to_ego_frame(points, ego_pos=(0, 0), ego_yaw=0):
    """
    points   : (N, 2) ndarray
    ego_pos  : (x, y)
    ego_yaw  : degree
    """
    if len(points) == 0:
        return points

    # 平行移動
    translated = points - np.array(ego_pos)

    # 回転行列
    yaw_rad = np.deg2rad(-ego_yaw)  # 逆回転
    c = np.cos(yaw_rad)
    s = np.sin(yaw_rad)
    R = np.array([[c, -s],
                  [s,  c]])

    # 回転
    transformed = translated.dot(R.T)

    return transformed

# ================================================
# シチュエーション生成
# ================================================
def make_situation():
    situation_list = ['straight', 'turn']

    aisle_width_range =[0.85, 1.5]
    aisle_length_range =[5, 10]
    treeline_width_range = [0.5, 1.0]
    treeline_direction_range = [-1/180*np.pi, 1/180*np.pi]  # rad
    headland_width_range =[2, 4]

    situation = 'straight'
    # ----- 直方体（長さ・幅・中心・向き） -----
    box_params = []
    if situation == 'straight':
        aisle_width = np.random.uniform(aisle_width_range[0], aisle_width_range[1])
        aisle_length = np.random.uniform(aisle_length_range[0], aisle_length_range[1])
        treeline_width = 0.5 #ここは固定
        treeline_direction = np.random.uniform(treeline_direction_range[0], treeline_direction_range[1])
        headland_width = 0.0 #未使用
        offset_longitudinal = np.random.uniform(0, aisle_length/2)
        # 左側の樹列
        box_params.append( ((offset_longitudinal, (aisle_width/2 + treeline_width/2)), 
                            aisle_length, treeline_width, treeline_direction) )
        # 右側の樹列
        box_params.append( ((offset_longitudinal, -(aisle_width/2 + treeline_width/2)), 
                            aisle_length, treeline_width, treeline_direction) )
        # 樹列の端部にゴール設定
        goal_pose = (aisle_length/4 + offset_longitudinal, 0.0)  # ゴール位置を(x, y)で指定
    elif situation == 'turn':
        print("Not implemented yet.")

    # printする
    # print("=== Situation Parameters ===")
    # print(f"situation: {situation}")
    # print(f"aisle_width: {aisle_width:.2f} m")
    # print(f"aisle_length: {aisle_length:.2f} m")
    # print(f"treeline_width: {treeline_width:.2f} m")
    # print(f"treeline_direction: {treeline_direction:.2f} deg")
    # print(f"headland_width: {headland_width:.2f} m")
    # print(f"offset_longitudinal: {offset_longitudinal:.2f} m")
    # print("============================")

    return box_params, goal_pose

# ================================================
# 当たり判定
# ================================================

def make_ego_polygon(ego_pos, ego_yaw, ego_width=0.5, ego_length=0.8):
    return create_box(center=ego_pos, length=ego_length, width=ego_width, yaw=ego_yaw)

def check_collision(ego_poly, obstacles):
    for obs in obstacles:
        if ego_poly.intersects(obs):
            return True
    return False

# ================================================
# 実行例
# ================================================
if __name__ == "__main__":

    # shapely Polygon リスト生成
    box_params, goal_pose = make_situation()
    obstacles = make_obstacles(box_params)

    # 自車
    ego_width = 0.5
    ego_length = 0.8
    ego_pose = np.array([0, 0], dtype=float)
    ego_yaw = 15 /180*np.pi  # ラジアン

    # LiDAR 点群生成
    points = simulate_lidar(
        pos=ego_pose,
        fov_deg=360,
        res_deg=2.0,
        max_range=40.0,
        obstacles=obstacles,
    )
    # 自車座標系に変換
    points_ego = transform_points_to_ego_frame(points, ego_pos=ego_pose, ego_yaw=ego_yaw)

    print(len(points))

    ego_poly = make_ego_polygon(ego_pos=ego_pose, ego_yaw=ego_yaw)
    # 描画
    draw_scene(obstacles, points, car_pos=ego_pose, car_poly=ego_poly, goal_pos=goal_pose)
    draw_ego_veiw(points_ego)
