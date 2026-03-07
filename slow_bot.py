import os
import time
import numpy as np
import cv2
import gymnasium as gym
from gymnasium import spaces
import vizdoom as vzd
from stable_baselines3 import PPO

class VizDoomEnv(gym.Env):
    def __init__(self, scenario_name="basic", frame_skip=4, render=False):
        super(VizDoomEnv, self).__init__()
        self.game = vzd.DoomGame()
        scenarios_path = os.path.join(os.path.dirname(vzd.__file__), "scenarios")
        self.game.load_config(os.path.join(scenarios_path, f"{scenario_name}.cfg"))
        self.game.set_window_visible(render)
        self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_640X480) # Higher res for you to see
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

def slow_motion_play():
    if not os.path.exists("vizdoom_ppo_basic.zip"):
        print("Error: Model not found. Please train first.")
        return

    print("Loading the trained brain...")
    model = PPO.load("vizdoom_ppo_basic")
    
    print("\nStarting SLOW-MOTION performance (10 episodes)...")
    env = VizDoomEnv(render=True)
    
    for ep in range(10):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs)
            obs, reward, done, truncated, info = env.step(action)
            
            # SLOW IT DOWN: 0.1s is roughly human reaction time (10 FPS)
            time.sleep(0.1) 
            
        print(f"Episode {ep+1} finished.")
    
    env.close()

if __name__ == "__main__":
    slow_motion_play()
