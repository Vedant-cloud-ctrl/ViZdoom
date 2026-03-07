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
        
        # Use deathmatch.cfg which is more flexible than cig.cfg
        config_path = os.path.join(scenarios_path, "deathmatch.cfg")
        self.game.load_config(config_path)
        
        # Force these for local training
        self.game.set_window_visible(render)
        self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
        
        # Deathmatch often needs a longer episode time
        self.game.set_episode_timeout(2100) # ~1 minute at 35fps
        
        try:
            self.game.init()
        except Exception as e:
            print(f"Failed to initialize ViZDoom: {e}")
            raise e
        
        # Actions: [Forward, Backward, Turn Left, Turn Right, Strafe Left, Strafe Right, Attack]
        self.action_space = spaces.Discrete(7)
        self.actions = [
            [True, False, False, False, False, False, False],
            [False, True, False, False, False, False, False],
            [False, False, True, False, False, False, False],
            [False, False, False, True, False, False, False],
            [False, False, False, False, True, False, False],
            [False, False, False, False, False, True, False],
            [False, False, False, False, False, False, True]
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
    print("--- DEATHMATCH MODE (STABLE) ---")
    print("Initializing environment...")
    try:
        env = VizDoomDeathmatch(render=False)
    except:
        return

    print("Training (20,000 steps)...")
    # Using a higher n_steps for more stable learning in complex maps
    model = PPO("CnnPolicy", env, verbose=1, learning_rate=0.0002, n_steps=2048)
    model.learn(total_timesteps=20000)
    env.close()
    
    print("\nTRAINING COMPLETE. Performance starting!")
    render_env = VizDoomDeathmatch(render=True)
    for ep in range(3):
        obs, _ = render_env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs)
            obs, reward, done, truncated, info = render_env.step(action)
            time.sleep(0.04) # Human-readable speed
        print(f"Match {ep+1} finished.")
    render_env.close()

if __name__ == "__main__":
    run_deathmatch()
