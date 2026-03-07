import os
import time
import numpy as np
import cv2
import gymnasium as gym
from gymnasium import spaces
import vizdoom as vzd
from stable_baselines3 import PPO

class VizDoomEnv(gym.Env):
    def __init__(self, scenario_name="defend_the_center", frame_skip=4, render=False):
        super(VizDoomEnv, self).__init__()
        self.game = vzd.DoomGame()
        scenarios_path = os.path.join(os.path.dirname(vzd.__file__), "scenarios")
        self.game.load_config(os.path.join(scenarios_path, f"{scenario_name}.cfg"))
        self.game.set_window_visible(render)
        self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        self.game.init()
        
        self.action_space = spaces.Discrete(3)
        self.actions = [[True, False, False], [False, True, False], [False, False, True]]
        self.observation_space = spaces.Box(low=0, high=255, shape=(64, 64, 1), dtype=np.uint8)
        self.frame_skip = frame_skip

    def step(self, action):
        reward = self.game.make_action(self.actions[action], self.frame_skip)
        done = self.game.is_episode_finished()
        if not done:
            state = self.game.get_state().screen_buffer
            state = self._preprocess(state)
        else:
            state = np.zeros(self.observation_space.shape, dtype=np.uint8)
        return state, reward, done, False, {}

    def reset(self, seed=None, options=None):
        self.game.new_episode()
        state = self.game.get_state().screen_buffer
        return self._preprocess(state), {}

    def _preprocess(self, img):
        img = cv2.resize(img, (64, 64))
        return np.expand_dims(img, axis=-1)

    def close(self):
        self.game.close()

def quick_hard_bot():
    print("Initializing Quick HARD LEVEL: Defend the Center...")
    env = VizDoomEnv(render=False)
    
    # 15,000 steps is the sweet spot for a quick demo
    print("Training the bot (this will take ~2 minutes)...")
    model = PPO("CnnPolicy", env, verbose=0, learning_rate=0.0001, n_steps=512)
    model.learn(total_timesteps=15000)
    model.save("vizdoom_ppo_hard_quick")
    env.close()
    
    print("\nStarting the performance! Watch the 360-degree action.")
    render_env = VizDoomEnv(render=True)
    for ep in range(5):
        obs, _ = render_env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs)
            obs, reward, done, truncated, info = render_env.step(action)
            time.sleep(0.01)
        print(f"Episode {ep+1} finished.")
    render_env.close()

if __name__ == "__main__":
    quick_hard_bot()
