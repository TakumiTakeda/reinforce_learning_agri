from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from env import SimpleLidarEnv
from make_situation import draw_scene
import matplotlib.pyplot as plt


def make_env():
    def _init():
        env = SimpleLidarEnv()   # 自作環境 
        return env
    return _init

num_envs = 8  # ← 並列数を指定

if __name__ == '__main__':
    env = SubprocVecEnv([make_env() for _ in range(num_envs)])
    model = PPO(
                "MlpPolicy",
                env,
                n_steps=2048,    # rollout 長さ
                batch_size=256,   # 更新バッチサイズ
                n_epochs=10,     # iteration 内で policy 更新回数
                learning_rate=3e-4,
                verbose=1,
                device="cuda"
            )
    
    import torch
    print(torch.cuda.is_available())   # → True
    print(torch.cuda.get_device_name())# → 4060 など
    print(model.policy.device)         # → cuda:0

    model.learn(total_timesteps=1e4)

    model.save("ppo_lidar_env")

    print("学習完了。モデルを保存しました。")

    # テスト実行
    # pcd = env.reset()
    # for step in range(100):
    #     # print(f"Step {step}")
    #     action, _ = model.predict(pcd, deterministic=True)   # ← pcdのみ渡す
    #     print(f"yaw: {action[0][0]:.2f}, dist: {action[0][1]:.2f}")
    #     pcd, reward, terminated, truncated = env.step(action)  
    #     pose, yaw, poly = env._get_ego_info()
    #     print(f"pos: {pose}, yaw: {yaw:.2f}, reward: {reward:.2f}")

    #     if terminated or truncated:
    #         print(f"終了: pos={env.pos}")
    #         break
    plt.ioff()
    plt.show()

    # draw_scene(env.obstacles, [], car_pos=pose, car_poly=poly, goal_pos=env.goal)
