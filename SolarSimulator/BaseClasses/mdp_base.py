import numpy as np
from abc import ABC, abstractmethod
from BaseClasses.transition_model_base import DeterministicTransitionLogic, StochasticTransitionLogic, ProbabilityModelFactory, AbstractTransitionLogic
from BaseClasses.environment_provider_base import AbstractEnvironmentProvider, DeterministicEnvironmentProvider

class AbstractMDP(ABC):
    def __init__(self,
                 battery_capacity_wh,
                 idle_power,
                 cruise_power,
                 takeoff_power,
                 landing_power,
                 failure_penalty,
                 delta_t,
                 gamma,
                 transition_model_name: str,
                 soc_increment: float,
                 env_provider: AbstractEnvironmentProvider,
                 takeoff_cruise_fraction: float = 1.0,
                 landing_cruise_fraction: float = 0.0):
        """Initialize the MDP with time series inputs.

        takeoff_cruise_fraction / landing_cruise_fraction: fraction of the takeoff
        (moored, a=1) and landing (flying, a=0) stages spent surveying at cruise, i.e.
        the observation gain on those stages. The defaults (1.0, 0.0) encode the
        original simplification that the climb is short relative to the stage, so a
        takeoff stage earns the full observation reward and a landing stage none.
        """
        self.battery_capacity_wh = battery_capacity_wh
        self.battery_capacity_joules = battery_capacity_wh * 3600
        self.idle_power = idle_power
        self.cruise_power = cruise_power
        self.takeoff_power = takeoff_power
        self.landing_power = landing_power
        self.failure_penalty = failure_penalty
        self.delta_t = delta_t
        self.gamma = gamma
        self.soc_increment = soc_increment
        self.env_provider = env_provider
        self.transition_model = ProbabilityModelFactory.select_probability_model(transition_model_name)
        # The constant floating/flying hazards are per-STEP probabilities calibrated at
        # a 15-min step. Rescale them so the cumulative wall-clock hazard over a mission
        # is delta_t-invariant (p_step = 1-(1-p_15)^(dt/15)); identity at delta_t=15.
        # Takeoff/landing sigmoids are per-maneuver, not per-step, and stay unscaled.
        if delta_t != 15:
            for attr in ("floating_failure", "flying_failure"):
                if hasattr(self.transition_model, attr):
                    p15 = float(getattr(self.transition_model, attr))
                    setattr(self.transition_model, attr,
                            1.0 - (1.0 - p15) ** (delta_t / 15.0))
        self.actions = [0, 1]
        for name, f in (("takeoff_cruise_fraction", takeoff_cruise_fraction),
                        ("landing_cruise_fraction", landing_cruise_fraction)):
            if not 0.0 <= float(f) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {f}")
        self.takeoff_cruise_fraction = float(takeoff_cruise_fraction)
        self.landing_cruise_fraction = float(landing_cruise_fraction)
        # observation_gain[mode, action]: multiplier on the stage observation reward.
        # Rows: 0 = moored (stay / take off), 1 = flying (land / continue), 2 = broken.
        self.observation_gain = np.array([
            [0.0, self.takeoff_cruise_fraction],
            [self.landing_cruise_fraction, 1.0],
            [0.0, 0.0],
        ])

    def obs_gain(self, states, actions):
        """Observation-reward multiplier for each (state, action) pair, shape (n,)."""
        modes = np.asarray(states)[:, 1].astype(int)
        return self.observation_gain[modes, np.asarray(actions, dtype=int)]

    def _get_states(self):
        soc = np.arange(0, 100 + self.soc_increment, float(self.soc_increment))
        modes = np.array([0, 1])
        soc_grid, mode_grid = np.meshgrid(soc, modes)
        states = np.column_stack((soc_grid.ravel(), mode_grid.ravel()))
        states = np.row_stack((states, np.array([-1.0, 2])))
        return states

    def _ensure_vectorized_input(self, x, name="input"):
        if not isinstance(x, np.ndarray):
            raise TypeError(f"{name} must be a numpy array, got {type(x)}.")

    def sample_sunlight(self, t: int, n: int) -> np.ndarray:
        return self.env_provider.sample_sunlight(t, n)
    
    def sample_wind_speed(self, t: int, n: int) -> np.ndarray:
        return self.env_provider.sample_wind_speed(t, n)
    
    @abstractmethod
    def transition(self, states: np.ndarray, actions: np.ndarray, t: int) -> np.ndarray:
        pass

    @abstractmethod
    def reward(self, states: np.ndarray, actions: np.ndarray, next_states: np.ndarray, t: int) -> np.ndarray:
        pass

    def step(self, states: np.ndarray, actions: np.ndarray, t: int):
        self._ensure_vectorized_input(states, "states")
        self._ensure_vectorized_input(actions, "actions")
        next_states = self.transition(states, actions, t)
        rewards = self.reward(states, actions, next_states, t)
        return next_states, rewards
    
    def get_obs(self,stage:int):
        return self.env_provider.sample_whale_observation(stage)

# class deterministicMDP(AbstractMDP):
#     def __init__(self, battery_capacity_wh, idle_power, cruise_power, takeoff_power,
#                  failure_penalty, delta_t, gamma, transition_model_name: str, soc_increment: float,
#                  env_provider: AbstractEnvironmentProvider):
#         super().__init__(battery_capacity_wh, idle_power, cruise_power, takeoff_power,
#                          failure_penalty, delta_t, gamma, transition_model_name, soc_increment, env_provider)
#         self.transition_logic = DeterministicTransitionLogic(
#             battery_capacity_joules=self.battery_capacity_joules,
#             soc_increment=self.soc_increment,
#             idle_power=self.idle_power,
#             cruise_power=self.cruise_power,
#             takeoff_power=self.takeoff_power,
#             delta_t=self.delta_t,
#             transition_model=self.transition_model,
#             env_provider=self.env_provider
#         )

#     def transition(self, states: np.ndarray, actions: np.ndarray, t: int) -> np.ndarray:
#         return self.transition_logic.transition(states, actions, t)

#     def reward(self, states: np.ndarray, actions: np.ndarray, next_states: np.ndarray, t: int) -> np.ndarray:
#         whale_reward = np.where(actions == 1, self.env_provider.sample_whale_observation(t,len(actions)), 0.0)
#         failure_penalty = np.where(next_states[:, 1] == 2, self.failure_penalty, 0.0)
#         rewards = whale_reward - failure_penalty
#         return rewards

class stochasticMDP(AbstractMDP):
    def __init__(self, battery_capacity_wh, idle_power, cruise_power, takeoff_power, landing_power,
                 failure_penalty, delta_t, gamma, transition_model_name: str, soc_increment: float,
                 env_provider: AbstractEnvironmentProvider,
                 takeoff_cruise_fraction: float = 1.0, landing_cruise_fraction: float = 0.0):
        super().__init__(battery_capacity_wh, idle_power, cruise_power, takeoff_power,landing_power,
                         failure_penalty, delta_t, gamma, transition_model_name, soc_increment, env_provider,
                         takeoff_cruise_fraction=takeoff_cruise_fraction,
                         landing_cruise_fraction=landing_cruise_fraction)
        self.transition_logic = StochasticTransitionLogic(
            battery_capacity_joules=self.battery_capacity_joules,
            soc_increment=self.soc_increment,
            idle_power=self.idle_power,
            cruise_power=self.cruise_power,
            takeoff_power=self.takeoff_power,
            landing_power=self.landing_power,
            delta_t=self.delta_t,
            transition_model=self.transition_model,
            env_provider=self.env_provider
        )

    def transition(self, states: np.ndarray, actions: np.ndarray, t: int) -> np.ndarray:
        """Apply the transition logic to the provided set of states and actions."""
        return self.transition_logic.transition(states, actions, t)

    def reward(self, states: np.ndarray, actions: np.ndarray, next_states: np.ndarray, t: int) -> np.ndarray:
        """Calculate the reward for taking the given actions in the provided states."""
        # TODO: Determine if the sampling of the reward here is appropriate.
        if isinstance(actions,int):
            length = 1
        else:
            length = len(actions)
        samples = self.env_provider.sample_whale_observation(t, length)
        # Stage observation reward scaled by the (mode, action) gain: 1 while cruising,
        # the configured cruise fraction on takeoff / landing stages, 0 while moored.
        rewards = self.obs_gain(states, actions) * samples
        fail_mask = next_states[:, 1] == 2
        rewards[fail_mask] -= self.failure_penalty
        return rewards

