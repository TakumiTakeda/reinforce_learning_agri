import gymnasium as gym
from gymnasium import spaces
import numpy as np
from make_situation import *


ACTION_YAW_MIN = -np.pi/3  # rad
ACTION_YAW_MAX = np.pi/3    # rad
ACTION_DIST_MIN = 0.1       # m
ACTION_DIST_MAX = 1.0       # m
IS_PLOT = False

class SimpleLidarEnv(gym.Env):
    def __init__(self):
        super().__init__()
        # LiDAR点群 N次元ベクトル（欠損値はmax_rangeで埋める例）
        self.lidar_dim = 121
        self.max_range = 10.0
        self.observation_space = spaces.Box(
            low=0.,
            high=self.max_range,
            shape=(self.lidar_dim,),
            dtype=np.float32
        )
        # 行動（出力）: 相対移動 [dx, dy] （-1〜1m）
        self.action_space = spaces.Box(
            low=np.array([ACTION_YAW_MIN, ACTION_DIST_MIN], dtype=np.float32),  # yaw, dist
            high=np.array([ACTION_YAW_MAX, ACTION_DIST_MAX], dtype=np.float32),
            shape=(2,),
            dtype=np.float32
        )
        self.goal = np.array([5.0, 0.0])  # ゴール座標
        self.min_dist_to_goal = float('inf')
        self.step_count = 0
        self.prev_distance_to_goal = 1.0
        self.total_reward = 0.0
        self.reward_history = []
        self.reset()

        #描画用
        if IS_PLOT:
            plt.ion()
            self.fig, self.ax = plt.subplots()
            self.line, = self.ax.plot([], [], '.',alpha=0.5)
            self.ax_x_max=100
            self.ax.set_xlim(0, self.ax_x_max)
            self.ax.set_ylim(-15.0, 30.0)
            self.ax.grid(True)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # 追加（推奨）→ 例: randomシードも設定したい場合
        self.pos = np.array([0., 0.])
        self.yaw = np.random.uniform(-5/180*np.pi, 5/180*np.pi)  # ラジアン
        self.done = False
        self.total_reward = 0.0
        self.min_dist_to_goal = float('inf')
        self.step_count = 0
        self.prev_distance_to_goal = 1.0
        self.obstacles, self.goal = self._get_situation()
        pcd = self._get_pcd()
        obs = pcd
        info = {}
        return obs, info  # obs返却

    def step(self, action):
        self.step_count += 1
        # action: [yaw, dist]
        yaw_delta = np.clip(action[0], ACTION_YAW_MIN, ACTION_YAW_MAX)  # ラジアンで制限
        dist = np.clip(action[1], ACTION_DIST_MIN, ACTION_DIST_MAX)        # 距離は0〜1m
        self.yaw += yaw_delta
        dx = dist * np.cos(self.yaw)
        dy = dist * np.sin(self.yaw)
        move = np.array([dx, dy])
        self.pos += move
        pcd = self._get_pcd()

        # 報酬計算
        reward = 0.0
        # 走行距離分の報酬加点
        # reward_distance = dist * 0.2  # 係数は調整可能
        # reward += reward_distance
        # 速度が速い(1回の移動距離が長い)ほど報酬加点
        # reward_speed = (dist-0.1) * 0.1  # 係数は調整可能
        # reward += reward_speed
        # ゴールへ近づいた報酬
        distance_to_goal = np.linalg.norm(self.goal - self.pos)
        reward_approaching_goal = max(0.0, (self.prev_distance_to_goal - distance_to_goal) * 0.5)
        reward += reward_approaching_goal
        self.prev_distance_to_goal = distance_to_goal
        # ゴールへの最短距離を保存
        self.min_dist_to_goal = min(distance_to_goal, self.min_dist_to_goal) 
        # ゴールに近づいたのに離れていった場合はペナルティ
        penalty_away_from_goal = 0.0
        if distance_to_goal > self.min_dist_to_goal + 0.1:
            penalty_away_from_goal = -0.3  # 調整可能
            reward += penalty_away_from_goal 

        # # 時間経過によるペナルティ
        # penalty_time = 0.0
        # THRESHOLD_STEP = 20
        # if self.step_count > THRESHOLD_STEP:
        #     penalty_time = -0.01 * (self.step_count - THRESHOLD_STEP)
        #     reward += penalty_time

        terminated = False  # ゴールや衝突で True
        truncated = False   # ステップ数上限などで True

        # 衝突判定: 当たり判定関数を使用
        ego_poly = make_ego_polygon(ego_pos=self.pos, ego_yaw=self.yaw)
        is_collision = check_collision(ego_poly, self.obstacles)
        if is_collision:
            penalty_collision = -5.0
            reward += penalty_collision
            self._end_step(reward)
            terminated = True
            print(f"衝突  ：Total Reward: {self.total_reward:.2f}")

        # ゴール到達判定
        if np.linalg.norm(self.pos - self.goal) < 0.3:
            reward_goal = 20.0
            reward += reward_goal
            self._end_step(reward)
            terminated = True
            print(f"ゴール：Total Reward: {self.total_reward:.2f}")

        self.total_reward += reward
        obs = pcd
        info = {}
        return obs, reward, terminated, truncated, info

    def _end_step(self, reward):
        self.total_reward += reward
        self.reward_history.append(self.total_reward)

        # 描画用
        if not IS_PLOT:
            return
        
        step_count = len(self.line.get_xdata()) + 1
        self.line.set_xdata(np.append(self.line.get_xdata(), step_count))
        self.line.set_ydata(np.append(self.line.get_ydata(), self.total_reward))

        # 移動平均の計算と描画
        window = self.ax_x_max // 10
        if len(self.reward_history) >= window:
            ma = np.convolve(self.reward_history, np.ones(window)/window, mode='valid')
            # 移動平均線を描画（毎回新しく描画し直す）
            if hasattr(self, 'ma_line'):
                self.ma_line.set_xdata(np.arange(window, step_count+1))
                self.ma_line.set_ydata(ma)
            else:
                self.ma_line, = self.ax.plot(np.arange(window, step_count+1), ma, color='orange', label='Moving Avg')
            self.ax.legend()


        if step_count > self.ax_x_max:
            self.ax_x_max *= 5
            self.ax.set_xlim(0, self.ax_x_max)
        plt.draw()
        plt.pause(0.01)

    def _get_situation(self):
        box_params, goal_pose = make_situation()
        obstacles = make_obstacles(box_params)
        goal = goal_pose
        return obstacles, goal

    def _get_pcd(self):
        # simulate_lidarで点群生成
        points = simulate_lidar(
                pos=self.pos,
                fov_deg=360,
                res_deg=3.0,
                max_range=40.0,
                obstacles=self.obstacles,
                )
        # 自車座標系に変換
        points_ego = transform_points_to_ego_frame(points, ego_pos=self.pos, ego_yaw=self.yaw)
        dists = np.linalg.norm(points_ego, axis=1)
        return dists
    
    def _get_ego_info(self):
        pose = self.pos
        yaw = self.yaw
        poly = make_ego_polygon(ego_pos=pose, ego_yaw=np.degrees(yaw))

        return pose, yaw, poly