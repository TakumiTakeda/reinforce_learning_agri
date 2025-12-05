from make_situation import *


box_params, goal_pose = make_situation()
obstacles = make_obstacles(box_params)

# 自車
ego_width = 0.5
ego_length = 0.8
ego_pose = np.array([0, 0], dtype=float)  # ←ここを修正
ego_yaw = 0 /180*np.pi  # ラジアン

trajectory = [ego_pose.copy()]
for i in range(10):
  yaw_delta = 0
  if i == 9:
      yaw_delta = 90 * np.pi / 180  # ラジアンで制限
  dist = 0.1       # 距離は0〜1m
  ego_yaw += yaw_delta
  dx = dist * np.cos(ego_yaw)
  dy = dist * np.sin(ego_yaw)
  move = np.array([dx, dy])
  ego_pose += move
  points=[]
  trajectory.append(ego_pose.copy())

ego_poly = make_ego_polygon(ego_pos=ego_pose, ego_yaw=ego_yaw)
draw_scene(obstacles, points, car_pos=ego_pose, car_poly=ego_poly, goal_pos=goal_pose, trajectory=trajectory)


