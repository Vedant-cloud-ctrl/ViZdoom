import os
import time
import numpy as np
import cv2
import gymnasium as gym
from gymnasium import spaces
import vizdoom as vzd
from stable_baselines3 import PPO

class VizDoomDeathmatch(gym.Env):
    def __init__(self, render=False):
        super(VizDoomDeathmatch, self).__init__()
        self.game = vzd.DoomGame()
        scenarios_path = os.path.join(os.path.dirname(vzd.__file__), "scenarios")
        # cig.cfg is the standard Deathmatch scenario
        self.game.load_config(os.path.join(scenarios_path, "cig.cfg"))
        self.game.set_window_visible(render)
        self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
        self.game.init()
        
        # Actions: [Forward, Backward, Turn Left, Turn Right, Left, Right, Attack]
        self.action_space = spaces.Discrete(7)
        self.actions = [
            [True, False, False, False, False, False, False], # Forward
            [False, True, False, False, False, False, False], # Backward
            [False, False, True, False, False, False, False], # Turn Left
            [False, False, False, True, False, False, False], # Turn Right
            [False, False, False, False, True, False, False], # Move Left
            [False, False, False, False, False, True, False], # Move Right
            [False, False, False, False, False, False, True]  # Attack
        ]
        
        self.observation_space = spaces.Box(low=0, high=255, shape=(64, 64, 1), dtype=np.uint8)

    def step(self, action):
        reward = self.game.make_action(self.actions[action], 4)
        done = self.game.is_episode_finished()
        if not done:
            state = self.game.get_state().screen_buffer
            state = cv2.resize(state, (64, 64))
            state = np.expand_dims(state, axis=-1)
        else:
            state = np.zeros(self.observation_space.shape, dtype=np.uint8)
        return state, reward, done, False, {}

    def reset(self, seed=None, options=None):
        self.game.new_episode()
        state = self.game.get_state().screen_buffer
        state = cv2.resize(state, (64, 64))
        state = np.expand_dims(state, axis=-1)
        return state, {}

    def close(self):
        self.game.close()

def run_deathmatch():
    print("--- DEATHMATCH MODE ---")
    print("Initializing environment...")
    env = VizDoomDeathmatch(render=False)
    
    # We'll do a quick training burst. 
    # NOTE: Real deathmatch bots train for millions of steps.
    # This bot will be a 'novice' explorer.
    print("Training the Deathmatch Bot (this will take ~3 minutes)...")
    model = PPO("CnnPolicy", env, verbose=1, learning_rate=0.0001, n_steps=1024)
    model.learn(total_timesteps=20000)
    env.close()
    
    print("\nTRAINING COMPLETE. Starting the performance!")
    print("The bot will navigate the map and hunt for opponents.")
    
    render_env = VizDoomDeathmatch(render=True)
    for ep in range(3): # 3 long episodes of deathmatch
        obs, _ = render_env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs)
            obs, reward, done, truncated, info = render_env.step(action)
            # SLOWED DOWN for your viewing: 0.05s delay
            time.sleep(0.05)
        print(f"Match {ep+1} concluded.")
    render_env.close()

if __name__ == "__main__":
    run_deathmatch()
