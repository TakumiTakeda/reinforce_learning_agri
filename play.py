from stable_baselines3 import PPO
from env import SimpleLidarEnv
from make_situation import draw_scene
import matplotlib.pyplot as plt

env = SimpleLidarEnv()
model = PPO.load("ppo_lidar_env", env=env)

# テスト実行
pcd, info = env.reset()
init_pose = env._get_ego_info()[0]
trajectory = [init_pose.copy()]
for step in range(100):
    # print(f"Step {step}")
    action, _ = model.predict(pcd, deterministic=True)   # ← pcdのみ渡す
    print(f"yaw: {action[0]:.2f}, dist: {action[1]:.2f}")
    pcd, reward, terminated, truncated, info = env.step(action)  
    pose, yaw, poly = env._get_ego_info()
    trajectory.append(pose.copy())  # ← ここを修正
    print(f"pos: {pose}, yaw: {yaw:.2f}, reward: {reward:.2f}")

    if terminated or truncated:
        print(f"終了: pos={env.pos}")
        break

plt.ioff()
plt.show()

draw_scene(env.obstacles, [], car_pos=pose, car_poly=poly, goal_pos=env.goal, trajectory=trajectory)