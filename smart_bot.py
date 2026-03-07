import os
import time
import numpy as np
import cv2
import gymnasium as gym
from gymnasium import spaces
import vizdoom as vzd
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

class VizDoomEnv(gym.Env):
    def __init__(self, scenario_name="basic", frame_skip=4, render=False):
        super(VizDoomEnv, self).__init__()
        
        # Initialize game
        self.game = vzd.DoomGame()
        scenarios_path = os.path.join(os.path.dirname(vzd.__file__), "scenarios")
        self.game.load_config(os.path.join(scenarios_path, f"{scenario_name}.cfg"))
        self.game.set_window_visible(render)
        self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        self.game.init()
        
        # Action space: [Shoot, Left, Right]
        self.action_space = spaces.Discrete(3)
        self.actions = [
            [True, False, False],  # Shoot
            [False, True, False],  # Left
            [False, False, True]   # Right
        ]
        
        # Observation space: 64x64 grayscale image
        self.observation_space = spaces.Box(low=0, high=255, shape=(64, 64, 1), dtype=np.uint8)
        self.frame_skip = frame_skip

    def step(self, action):
        reward = self.game.make_action(self.actions[action], self.frame_skip)
        
        done = self.game.is_episode_finished()
        truncated = False
        
        if not done:
            state = self.game.get_state().screen_buffer
            state = self._preprocess(state)
            info = {}
        else:
            state = np.zeros(self.observation_space.shape, dtype=np.uint8)
            info = {}
            
        return state, reward, done, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.game.new_episode()
        state = self.game.get_state().screen_buffer
        return self._preprocess(state), {}

    def _preprocess(self, img):
        img = cv2.resize(img, (64, 64))
        return np.expand_dims(img, axis=-1)

    def close(self):
        self.game.close()

def train_and_play():
    print("Initializing Environment...")
    env = VizDoomEnv(render=False)
    
    print("Training the bot (this will take ~1-2 minutes)...")
    model = PPO("CnnPolicy", env, verbose=0, learning_rate=0.0001, n_steps=512)
    model.learn(total_timesteps=10000)
    model.save("vizdoom_ppo_basic")
    env.close()
    print("Training complete! Model saved.")

    print("\nStarting the performance! Watch the game window.")
    # Create environment with rendering enabled
    render_env = VizDoomEnv(render=True)
    
    episodes = 5
    for ep in range(episodes):
        obs, _ = render_env.reset()
        done = False
        total_reward = 0
        while not done:
            action, _ = model.predict(obs)
            obs, reward, done, truncated, info = render_env.step(action)
            total_reward += reward
            time.sleep(0.02) # Slow it down for visibility
        print(f"Episode {ep+1} finished. Reward: {total_reward}")
    
    render_env.close()

if __name__ == "__main__":
    train_and_play()
