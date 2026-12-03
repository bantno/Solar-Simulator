import argparse
import multiprocessing
from typing import List, Dict, Tuple, Optional
from itertools import product
import os


import yaml
import numpy as np
import pandas as pd

from BaseClasses.seaplane_base import Seaplane
from BaseClasses.environment_provider_base import (
    StochasticWindSolarEnvironmentProvider,
    HistoricalBootstrapEnvironmentProvider,
    CrossModelEnvironmentProvider,
)
from BaseClasses.mdp_base import stochasticMDP
from BaseClasses.backward_induction_base import mdpAnalyticalBackwardSolver
from BaseClasses.simulation_base import (
    OptimalContinuousAnalyticalPolicySimulation,
    UnifiedThresholdContinuousSimulation,
)
from BaseClasses.simulation_run_manager import SimulationRunManager
from BaseClasses.whale_base import WhaleRewardSeriesFactory


def _derive_chain_path(data_path: str, n_bins: Optional[int] = None) -> str:
    """Default wind-chain artifact path: insert '_windchain' (plus '_q<n_bins>' for a
    quantile chain under the hold-out) before the extension."""
    base, ext = os.path.splitext(data_path)
    tag = f"_q{int(n_bins)}" if n_bins is not None else ""
    return f"{base}_windchain{tag}{ext or '.pkl'}"


def wind_chain_needed(config: Dict) -> bool:
    """True when a run reads the wind-chain artifact: a chain-solved policy, or any policy
    rolled out in the chain model's synthetic weather (synthetic_world: chain)."""
    return bool((config.get("wind_chain") or {}).get("enabled", False)
                or config.get("synthetic_world") == "chain")


def _derive_solar_chain_path(data_path: str) -> str:
    """Default solar-chain artifact path: insert '_solarchain' before the extension."""
    base, ext = os.path.splitext(data_path)
    return f"{base}_solarchain{ext or '.pkl'}"


def _derive_histcube_path(data_path: str) -> str:
    """Default historical-cube artifact path: insert '_histcube' before the extension."""
    base, ext = os.path.splitext(data_path)
    return f"{base}_histcube{ext or '.pkl'}"


def _resolve_data_path(data_path: str, clearsky_model: str) -> str:
    """Expected-data path for the configured clear-sky model.

    Artifacts normalized with different clear-sky envelopes are not
    interchangeable, so a non-default model gets its own file: '_<model>' is
    inserted before the extension (and the derived windchain/solarchain/histcube
    paths inherit the suffix). The default "fatemi" keeps the configured path,
    preserving the original pipeline byte-for-byte.
    """
    if clearsky_model in (None, "fatemi"):
        return data_path
    base, ext = os.path.splitext(data_path)
    return f"{base}_{clearsky_model}{ext or '.pkl'}"


# ----------------------------------------------------------------------------------
# Year-split hold-out (standard practice since 2026-10-24)
# ----------------------------------------------------------------------------------
# The solver's distributions and chains are fitted on `fit_years`; historical-weather
# episodes are bootstrapped from `eval_years`, so the policy is never scored on weather
# it was fitted to. A config without a `holdout` key gets this default. `holdout: false`
# runs in-sample on the full record (the pre-standard behaviour).
DEFAULT_HOLDOUT = {
    "fit_years": [1950, 2002],
    "eval_years": [2003, 2022],
    "rollout_years": "eval",
}

# Explicit artifact paths mean hand-built files (e.g. the 2026-10-20 APL hold-out); the
# hold-out cannot re-derive them, so the two are never combined.
_EXPLICIT_ARTIFACT_KEYS = (
    ("wind_chain", "path"),
    ("solar_chain", "path"),
    ("historical_weather", "path"),
)


def _year_range(value, name: str) -> List[int]:
    try:
        a, b = (int(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"holdout.{name} must be [first_year, last_year], got {value!r}")
    if a > b:
        raise ValueError(f"holdout.{name} runs backwards: {value!r}")
    return [a, b]


def holdout_spec(config: Dict) -> Optional[Dict]:
    """Normalized hold-out spec for a config, or None for an in-sample run.

    Config (all keys optional; omit the block entirely for the default):
        holdout:
            enabled: true                 # false -> in-sample on the full record
            fit_years: [1950, 2002]       # solver distributions + wind/solar chains
            eval_years: [2003, 2022]      # historical bootstrap cube for episodes
            rollout_years: eval           # 'fit' rolls out on the fit years instead
                                          # (e.g. to tune a threshold without
                                          # touching the evaluation years)
    `holdout: false` (or null) is the in-sample switch. A config that sets an explicit
    wind_chain/solar_chain/historical_weather path and has no holdout key is treated as
    in-sample (legacy hand-built artifacts); asking for a hold-out together with explicit
    paths is an error.
    """
    explicit = [f"{blk}.{key}" for blk, key in _EXPLICIT_ARTIFACT_KEYS
                if (config.get(blk) or {}).get(key)]
    if "holdout" not in config:
        if explicit:
            return None
        raw = {}
    else:
        raw = config["holdout"]
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"holdout must be a mapping, true or false; got {raw!r}")
    if not raw.get("enabled", True):
        return None
    if explicit:
        raise ValueError(
            "holdout is enabled but the config also sets explicit artifact path(s) "
            f"{explicit}. Remove the paths to let the hold-out derive and build its own "
            "artifacts, or set `holdout: false` to use the hand-built files as given."
        )
    fit = _year_range(raw.get("fit_years", DEFAULT_HOLDOUT["fit_years"]), "fit_years")
    ev = _year_range(raw.get("eval_years", DEFAULT_HOLDOUT["eval_years"]), "eval_years")
    if fit[0] <= ev[1] and ev[0] <= fit[1]:
        raise ValueError(f"holdout fit_years {fit} and eval_years {ev} overlap")
    rollout = raw.get("rollout_years", DEFAULT_HOLDOUT["rollout_years"])
    if rollout not in ("eval", "fit"):
        raise ValueError(f"holdout.rollout_years must be 'eval' or 'fit', got {rollout!r}")
    return {"fit_years": fit, "eval_years": ev, "rollout_years": rollout}


def _insert_tag(path: str, tag: str) -> str:
    base, ext = os.path.splitext(path)
    return f"{base}{tag}{ext or '.pkl'}"


def resolve_artifact_paths(config: Dict, location: Dict) -> Dict:
    """Every artifact path a run at `location` reads, after clear-sky and hold-out rules.

    Returns a dict with keys expected_data, wind_chain, solar_chain, histcube, holdout
    (the normalized spec or None), and fit_years / cube_years (year ranges the files are
    built from; None means the full record). Explicit config paths win; everything else
    is derived from the location's data_path:

        in-sample:  <data>.pkl, <data>_windchain.pkl, <data>_histcube.pkl
        hold-out:   <data>_fit1950-2002.pkl, <data>_fit1950-2002_windchain_q4.pkl,
                    <data>_eval2003-2022_histcube.pkl

    Under the hold-out a quantile chain's file name carries its bin count (q4 above), so
    configs with different wind_chain.n_bins never share, and rebuild, one file. A chain
    with explicit bin_edges keeps the plain _windchain name (provisioning rebuilds it when
    the edges change), as do in-sample runs (pre-hold-out file names).
    """
    base = _resolve_data_path(location["data_path"], config.get("clearsky_model", "fatemi"))
    spec = holdout_spec(config)
    wc = config.get("wind_chain") or {}
    sc = config.get("solar_chain") or {}
    hw = config.get("historical_weather") or {}
    if spec is None:
        expected, fit_years, cube_years = base, None, None
        cube_default = _derive_histcube_path(base)
    else:
        fit_years = spec["fit_years"]
        expected = _insert_tag(base, f"_fit{fit_years[0]}-{fit_years[1]}")
        if spec["rollout_years"] == "eval":
            cube_years = spec["eval_years"]
            cube_default = _derive_histcube_path(
                _insert_tag(base, f"_eval{cube_years[0]}-{cube_years[1]}"))
        else:
            cube_years = fit_years
            cube_default = _derive_histcube_path(expected)
    # Same default bin count as provisioning (harness/run_experiment.py).
    chain_bins = (int(wc.get("n_bins", 3))
                  if spec is not None and wc.get("bin_edges") is None else None)
    return {
        "expected_data": expected,
        "wind_chain": wc.get("path") or _derive_chain_path(expected, chain_bins),
        "solar_chain": sc.get("path") or _derive_solar_chain_path(expected),
        "histcube": hw.get("path") or cube_default,
        "holdout": spec,
        "fit_years": fit_years,
        "cube_years": cube_years,
    }


def _read_artifact(path: str, what: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{what} artifact not found: {path}. Run through harness/run_experiment.py "
            "(or Scripts/run_chain_sweep.py --provision-only), which builds missing "
            "artifacts, including the hold-out's year-split files."
        )
    return pd.read_pickle(path)


def _load_wind_chain(config: Dict, data_path: str, path: str = None):
    """Return the wind-chain artifact dict if config enables it, else None.

    Config:
        wind_chain:
            enabled: true|false   (default false)
            path: <optional>      (default derived from the resolved data_path)
    """
    wc = config.get("wind_chain") or {}
    if not wc.get("enabled", False):
        return None
    path = path or wc.get("path") or _derive_chain_path(data_path)
    return _read_artifact(path, "wind-chain")


def _load_solar_chain(config: Dict, data_path: str, path: str = None):
    """Return the solar-chain artifact dict if config enables it, else None.

    Config:
        solar_chain:
            enabled: true|false   (default false)
            path: <optional>      (default derived from the resolved data_path)
    """
    sc = config.get("solar_chain") or {}
    if not sc.get("enabled", False):
        return None
    path = path or sc.get("path") or _derive_solar_chain_path(data_path)
    return _read_artifact(path, "solar-chain")


def _load_historical_cube(config: Dict, data_path: str, path: str = None) -> dict:
    """Load the historical-weather calendar cube artifact.

    Config:
        historical_weather:
            enabled: true|false   (default false)
            path: <optional>      (default derived from the resolved data_path)
            block_length_days: 7  (default)
    """
    hw = config.get("historical_weather") or {}
    path = path or hw.get("path") or _derive_histcube_path(data_path)
    return _read_artifact(path, "historical-cube")


def _start_offset_min(start_dt: pd.Timestamp) -> int:
    """Minutes after midnight at which stage 0 begins (aligns block-based whale series)."""
    return int(start_dt.hour) * 60 + int(start_dt.minute)


# Config key -> create_series kwarg for the series-specific whale options
# (``custom``: block values; ``encounter``: species card / platform / light).
_WHALE_OPTION_KEYS = {
    "whale_block_values": "block_values",
    "whale_block_hours": "block_hours",
    "whale_species": "species",
    "whale_platform": "platform",
    "whale_light": "light",
}


def _whale_kwargs_from_config(config: Dict, location: Dict = None) -> Dict:
    """Series-specific whale options from the config (and the location's density),
    passed through to the factory."""
    kw: Dict = {}
    for key, name in _WHALE_OPTION_KEYS.items():
        if config.get(key) is not None:
            kw[name] = config[key]
    if "block_values" in kw:
        kw["block_values"] = [float(v) for v in kw["block_values"]]
    if "block_hours" in kw:
        kw["block_hours"] = float(kw["block_hours"])
    if location is not None and location.get("density_per_km2") is not None:
        kw["density_per_km2"] = location["density_per_km2"]
    return kw


class EnvironmentLoader:
    """Helper to load and prepare environmental data for a given location."""
    def __init__(
        self,
        data_path: str,
        start_dt: pd.Timestamp,
        horizon: int,
        delta_t: int,
        solar_model: str,
        whale_type: str,
        wind_chain: dict = None,
        solar_chain: dict = None,
        solar_panel_kwargs: dict = None,
        whale_kwargs: dict = None,
    ):
        self.data_path = data_path
        self.start_dt = start_dt
        self.horizon = horizon
        self.delta_t = delta_t
        self.solar_model = solar_model
        self.solar_panel_kwargs = solar_panel_kwargs
        self.whale_type = whale_type
        self.whale_kwargs = dict(whale_kwargs or {})
        # Optional Markov-chain artifacts (dicts from create_weather_distributions); None -> i.i.d.
        self.wind_chain = wind_chain
        self.solar_chain = solar_chain

    def _find_start_index(self, df: pd.DataFrame) -> int:
        mask = (
            (df["month"] == self.start_dt.month) &
            (df["day"] == self.start_dt.day) &
            (df["hour"] == self.start_dt.hour) &
            (df["minute"] == self.start_dt.minute)
        )
        if not mask.any():
            raise ValueError(f"No data for start time {self.start_dt}")
        return mask.idxmax()

    def _slice_window(self, df: pd.DataFrame, start_idx: int) -> pd.DataFrame:
        total = len(df)
        idxs = np.arange(start_idx, start_idx + self.horizon) % total
        return df.iloc[idxs].reset_index(drop=True)

    def _extract_distributions(
        self, window: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        wind_k = window["weibull_k"].values
        wind_scale = window["weibull_scale"].values
        solar_a = window["beta_alpha"].values
        solar_b = window["beta_beta"].values
        cs = window["clearsky_irradiance"].values
        wind_dist = np.column_stack(tup=(wind_k, wind_scale))
        solar_dist = np.column_stack(tup=(solar_a, solar_b, cs))
        whale_series = WhaleRewardSeriesFactory.create_series(
            self.whale_type, self.horizon,
            delta_t=self.delta_t,
            start_offset_min=_start_offset_min(self.start_dt),
            start_month=int(self.start_dt.month),
            solar_cs=cs,
            **self.whale_kwargs,
        )
        return wind_dist, solar_dist, whale_series

    def _build_per_stage_transition(self, window: pd.DataFrame):
        """Map each stage's (month, hour) to its fitted transition matrix; None if i.i.d."""
        if self.wind_chain is None:
            return None, None
        bin_edges = self.wind_chain["bin_edges"]
        Tmat = self.wind_chain["transition_by_month_hour"]  # (13, 24, n_bins, n_bins)
        months = window["month"].values.astype(int)
        hours = window["hour"].values.astype(int)
        wind_transition = Tmat[months, hours]               # (horizon, n_bins, n_bins)
        return bin_edges, wind_transition

    def _build_per_stage_solar_transition(self, window: pd.DataFrame):
        """Per-stage solar transition stack + validity mask; (None, None) if i.i.d.

        transition[t] governs the move OUT of stage t (the provider advances with it,
        the solver contracts V_{t+1} with it), so:
          - both stages valid          -> the fitted (month, hour) matrix,
          - last invalid stage before a dawn WITH an in-window dusk
                                       -> the fitted dusk->dawn matrix (day-to-day
                                          persistence channel; the product of the
                                          night's identities and this one matrix
                                          equals the fitted day transition),
          - anything else (night hold, dawn with no preceding in-window dusk,
            end of window)             -> identity (bin held).
        Validity = the window's clearsky_irradiance above the artifact's fit gate,
        so solver, provider, and fit all agree on where the index exists.
        """
        if self.solar_chain is None:
            return None, None
        n_g = int(self.solar_chain["n_bins"])
        Tmat = self.solar_chain["transition_by_month_hour"]   # (13, 24, n_g, n_g)
        Dmat = self.solar_chain["dawn_transition_by_month"]   # (13, n_g, n_g)
        thr = float(self.solar_chain.get("valid_threshold_wm2", 200.0))
        cs = np.nan_to_num(window["clearsky_irradiance"].values.astype(float))
        valid = cs > thr
        months = window["month"].values.astype(int)
        hours = window["hour"].values.astype(int)

        H = len(window)
        stack = np.tile(np.eye(n_g), (H, 1, 1))
        seen_valid = False
        for t in range(H - 1):
            seen_valid = seen_valid or valid[t]
            if valid[t] and valid[t + 1]:
                stack[t] = Tmat[months[t], hours[t]]
            elif (not valid[t]) and valid[t + 1] and seen_valid:
                stack[t] = Dmat[months[t + 1]]
        return stack, valid

    def _build_env_provider(
        self,
        wind_dist: np.ndarray,
        solar_dist: np.ndarray,
        whale_series: np.ndarray,
        wind_bin_edges: np.ndarray = None,
        wind_transition: np.ndarray = None,
        solar_transition: np.ndarray = None,
        solar_valid: np.ndarray = None,
    ) -> StochasticWindSolarEnvironmentProvider:
        return StochasticWindSolarEnvironmentProvider(
            solar_distributions=solar_dist,
            wind_distributions=wind_dist,
            whale_reward_series=whale_series,
            delta_t_min=self.delta_t,
            solar_panel_model=self.solar_model,
            wind_bin_edges=wind_bin_edges,
            wind_transition=wind_transition,
            solar_transition=solar_transition,
            solar_valid=solar_valid,
            solar_panel_kwargs=self.solar_panel_kwargs,
        )

    def load(self) -> StochasticWindSolarEnvironmentProvider:
        df = pd.read_pickle(self.data_path)
        start_idx = self._find_start_index(df)
        window = self._slice_window(df, start_idx)
        wind_dist, solar_dist, whale_series = self._extract_distributions(window)
        bin_edges, wind_transition = self._build_per_stage_transition(window)
        solar_transition, solar_valid = self._build_per_stage_solar_transition(window)
        return self._build_env_provider(
            wind_dist, solar_dist, whale_series,
            wind_bin_edges=bin_edges, wind_transition=wind_transition,
            solar_transition=solar_transition, solar_valid=solar_valid,
        )


class SimulationFactory:
    def __init__(
        self,
        config: Dict,
        location: Dict,
        horizon: int,
        failure_penalty: float,
        config_name: Optional[str] = None,
    ):
        """Factory to set up MDP parameters and simulations
        for given config, location, horizon, and penalty.
        """
        self.config_name = config_name
        self.config = config
        self.location = location
        self.horizon = horizon
        self.failure_penalty = failure_penalty
        self.delta_t = config.get("delta_t", 15)
        self.start_dt = pd.to_datetime(config["start_datetime"])
        self.transition_model = config.get("transition_model", "moderate")
        self.solar_model = config.get("solar_panel_model", "constant")
        self.solar_panel_kwargs = config.get("solar_panel_kwargs") or None
        self.whale_type = config.get("whale_series", "JoA2026")
        self.whale_kwargs = _whale_kwargs_from_config(config, location)
        # Fraction of the takeoff / landing stage spent surveying at cruise (observation
        # gain on those stages). Defaults reproduce the original "climb is short relative
        # to the stage" model: takeoff earns the full stage, landing earns nothing.
        # "auto" derives 1 - t_maneuver / delta_t from the seaplane climb/descent model.
        self.takeoff_cruise_fraction = config.get("takeoff_cruise_fraction", 1.0)
        self.landing_cruise_fraction = config.get("landing_cruise_fraction", 0.0)
        # Clear-sky envelope for the expected-data / chain artifacts ("fatemi"
        # default = original pipeline; non-default models resolve to suffixed files).
        self.clearsky_model = config.get("clearsky_model", "fatemi")
        # Clear-sky suffix + year-split hold-out (fit-years tables for the solver,
        # eval-years cube for historical rollouts); see resolve_artifact_paths.
        self.artifact_paths = resolve_artifact_paths(config, location)
        data_path = self.artifact_paths["expected_data"]
        # self.soc_increment = config.get("soc_increment", 1.0)
        self.energy_increment_wh = config.get("energy_increment_wh", None)

        # Optional wind / solar Markov-chains (persistence). Default off -> i.i.d. weather.
        wind_chain = _load_wind_chain(config, data_path, self.artifact_paths["wind_chain"])
        solar_chain = _load_solar_chain(config, data_path, self.artifact_paths["solar_chain"])

        loader = EnvironmentLoader(
            data_path=data_path,
            start_dt=self.start_dt,
            horizon=self.horizon,
            delta_t=self.delta_t,
            solar_model=self.solar_model,
            whale_type=self.whale_type,
            wind_chain=wind_chain,
            solar_chain=solar_chain,
            solar_panel_kwargs=self.solar_panel_kwargs,
            whale_kwargs=self.whale_kwargs,
        )
        self.env_provider = loader.load()

        # Optional historical-weather bootstrap provider (used for episode rollouts; the
        # distributional env_provider above is still used for solving the optimal policy).
        self.sim_env_provider = None
        hw_cfg = config.get("historical_weather") or {}
        if hw_cfg.get("enabled", False):
            cube = _load_historical_cube(config, data_path, self.artifact_paths["histcube"])
            whale_series = WhaleRewardSeriesFactory.create_series(
                self.whale_type, self.horizon,
                delta_t=self.delta_t,
                start_offset_min=_start_offset_min(self.start_dt),
                start_month=int(self.start_dt.month),
                solar_cs=self.env_provider.solar_cs,
                **self.whale_kwargs,
            )
            block_days = float(hw_cfg.get("block_length_days", 7))
            block_steps = int(block_days * 24 * 60 / self.delta_t)
            # For chain-solved evaluation: share the distributional provider's bin edges /
            # per-stage transitions / stage Betas so the value table is indexed
            # consistently on real weather.
            ep = self.env_provider
            hist_bin_edges = ep.wind_bin_edges if ep.use_wind_chain else None
            hist_wind_transition = ep.wind_transition if ep.use_wind_chain else None
            hist_solar_dist = (
                np.column_stack((ep.solar_alpha, ep.solar_beta, ep.solar_cs))
                if ep.use_solar_chain else None
            )
            hist_solar_transition = ep.solar_transition if ep.use_solar_chain else None
            hist_solar_valid = ep.solar_valid if ep.use_solar_chain else None
            self.sim_env_provider = HistoricalBootstrapEnvironmentProvider(
                cube=cube,
                start_dt=self.start_dt,
                horizon=self.horizon,
                delta_t_min=float(self.delta_t),
                block_length_steps=block_steps,
                solar_panel_model=self.solar_model,
                whale_reward_series=whale_series,
                wind_bin_edges=hist_bin_edges,
                wind_transition=hist_wind_transition,
                solar_distributions=hist_solar_dist,
                solar_transition=hist_solar_transition,
                solar_valid=hist_solar_valid,
                solar_panel_kwargs=self.solar_panel_kwargs,
            )

        # Optional cross-model rollouts in synthetic weather (no historical weather):
        #     synthetic_world: iid | chain
        # rolls the policy out in that weather model instead of the solver's own, e.g. the
        # i.i.d.-solved policy in the wind chain's weather. Omitted, or equal to the
        # solver's model, rollouts use the solver's provider (the native world). The world
        # provider is built exactly as that model's own runs build it and is reset to the
        # same seed, so policies scored in one world see identical weather.
        world = config.get("synthetic_world")
        if world is not None and not hw_cfg.get("enabled", False):
            if world not in ("iid", "chain"):
                raise ValueError(f"synthetic_world must be 'iid' or 'chain', got {world!r}")
            if solar_chain is not None:
                raise ValueError("synthetic_world does not support solar_chain runs")
            if (world == "chain") != (wind_chain is not None):
                world_chain = (_read_artifact(self.artifact_paths["wind_chain"], "wind-chain")
                               if world == "chain" else None)
                world_provider = EnvironmentLoader(
                    data_path=data_path, start_dt=self.start_dt, horizon=self.horizon,
                    delta_t=self.delta_t, solar_model=self.solar_model,
                    whale_type=self.whale_type, wind_chain=world_chain, solar_chain=None,
                    solar_panel_kwargs=self.solar_panel_kwargs,
                    whale_kwargs=self.whale_kwargs,
                ).load()
                self.sim_env_provider = CrossModelEnvironmentProvider(
                    world_provider, self.env_provider)

    def _compute_power_params(self, capacity_wh: float) -> Dict[str, float]:
        plane = Seaplane(
            lat=self.location.get("latitude", 0.0),
            lon=self.location.get("longitude", 0.0),
            tz=self.location.get("timezone", "UTC"),
            capacity=capacity_wh / 22.2,
            delta_t_min=self.delta_t,
        )
        return plane.get_mdp_power_params()

    def _resolve_cruise_fractions(self, capacity_wh: float) -> Tuple[float, float]:
        """Resolve takeoff/landing cruise fractions; "auto" uses the seaplane maneuver times."""
        f_to = self.takeoff_cruise_fraction
        f_ld = self.landing_cruise_fraction
        if f_to == "auto" or f_ld == "auto":
            plane = Seaplane(
                lat=self.location.get("latitude", 0.0),
                lon=self.location.get("longitude", 0.0),
                tz=self.location.get("timezone", "UTC"),
                capacity=capacity_wh / 22.2,
            )
            times = plane.get_maneuver_times_s()
            stage_s = float(self.delta_t) * 60.0
            if f_to == "auto":
                f_to = max(0.0, 1.0 - times["climb_time_s"] / stage_s)
            if f_ld == "auto":
                f_ld = max(0.0, 1.0 - times["descent_time_s"] / stage_s)
        return float(f_to), float(f_ld)

    def build_mdp(self, capacity_wh: float) -> stochasticMDP:
        params = self._compute_power_params(capacity_wh)
        takeoff_fraction, landing_fraction = self._resolve_cruise_fractions(capacity_wh)
        
        # Convert absolute Wh‐step to percent, if requested
        if self.energy_increment_wh is not None:
            soc_inc = (self.energy_increment_wh / capacity_wh) * 100.0
        # else:
        #     soc_inc = self.soc_increment

        return stochasticMDP(
            battery_capacity_wh=capacity_wh,
            idle_power=params["idle_power"],
            cruise_power=params["cruise_power"],
            takeoff_power=params["takeoff_power"],
            landing_power=params["landing_power"],
            failure_penalty=self.failure_penalty,
            delta_t=self.delta_t,
            gamma=1.0,
            transition_model_name=self.transition_model,
            soc_increment=soc_inc,
            env_provider=self.env_provider,
            takeoff_cruise_fraction=takeoff_fraction,
            landing_cruise_fraction=landing_fraction,
        )

    def create_simulation(
        self,
        sim_type: str,
        cap: float,
        threshold: Optional[float] = None,
        wind_threshold: Optional[float] = None,
        save_states: bool = False,
        full_history_episodes: Optional[int] = None,
    ):
        
        state0 = np.array([100.0, 0])
        start_str = self.start_dt.strftime("%Y-%m-%d %H:%M:%S")
        mdp = self.build_mdp(cap)
        # Use the historical-bootstrap provider for episode rollouts when enabled;
        # the distributional provider is used only for solving (build_mdp above).
        sim_env = self.sim_env_provider if self.sim_env_provider is not None else self.env_provider

        if sim_type == "threshold":
            sim = UnifiedThresholdContinuousSimulation(
                    mdp, self.horizon, state0,
                    observation_threshold=threshold,
                    wind_threshold=wind_threshold,
                    start_datetime=start_str,
                    env_provider=sim_env,
                    save_history=save_states,
                    full_history_episodes=full_history_episodes,
                )
            sim.location = self.location
            sim.failure_penalty = self.failure_penalty
            if self.energy_increment_wh is not None:
                soc_inc = (self.energy_increment_wh / cap) * 100.0
                sim.soc_increment = soc_inc
            return sim

        if sim_type == "optimal":
            # Optional run-output dir (set by the harness) redirects the value-table .npy.
            output_dir = self.config.get("_run_output_dir")
            solver = mdpAnalyticalBackwardSolver(
                mdp, self.horizon, sim_name_prefix=self.config_name, output_dir=output_dir
            )
            solver.set_start_date(start_str)
            sim = OptimalContinuousAnalyticalPolicySimulation(
                solver, self.horizon, state0,
                start_datetime=start_str,
                env_provider=sim_env,
                save_history=save_states,
                full_history_episodes=full_history_episodes,
            )
            sim.location = self.location
            sim.failure_penalty = self.failure_penalty
            if self.energy_increment_wh is not None:
                soc_inc = (self.energy_increment_wh / cap) * 100.0
                sim.soc_increment = soc_inc
            return sim
        raise ValueError(f"Unknown simulation type: {sim_type}")


class YAMLSimulationRunner:
    def __init__(self, config_path: str):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        self.start_datetimes = self.config.get("start_datetimes",
                                       [ self.config.get("start_datetime") ])
        self.config_basename = os.path.splitext(os.path.basename(config_path))[0]
        # Hyperparameter lists with fallbacks
        #  — allow multiple horizons
        self.horizons = self.config.get("horizons") or [self.config.get("horizon")]
        #  — allow multiple failure penalties (or fall back to a single one)
        self.failure_penalties = (
            self.config.get("failure_penalties")
            or [ self.config.get("failure_penalty", 15) ]
        )

        if "locations" in self.config:
            self.locations = self.config["locations"]
        else:
            # Fallback to single data_path
            self.locations = [{
                "data_path": self.config["data_path"],
                "latitude": self.config.get("latitude", 0.0),
                "longitude": self.config.get("longitude", 0.0),
                "timezone": self.config.get("timezone", "UTC"),
            }],

    def _build_param_list(self) -> List[Tuple]:
        """Build a list of parameters for each simulation type.
        Each entry is a tuple of (factory, sim_type, cap, threshold, wind_threshold).
        """

        thresholds      = self.config.get("threshold_values", [])
        wind_thresholds = self.config.get("wind_thresholds", [])
        params: List[Tuple] = []
        # One factory per (start, location, horizon, penalty, kind): a factory only loads
        # data and builds providers, and create_simulation does not mutate it, so the
        # capacity x threshold combos of a case can share it. This avoids reloading the
        # expected-data table and bootstrap cube for every threshold sim (about 1.5 s each).
        # Pool workers receive pickled copies; serial runs reset the provider per rollout.
        factories: Dict[Tuple, "SimulationFactory"] = {}

        def _factory_for(start_dt, loc_idx, loc, H, fp, config_name):
            key = (start_dt, loc_idx, H, fp, config_name)
            if key not in factories:
                factories[key] = SimulationFactory(self.config, loc, H, fp,
                                                   config_name=config_name)
            return factories[key]

        for start_dt in self.start_datetimes:
            # temporarily override the single start_datetime
            self.config["start_datetime"] = start_dt
            # 1) Threshold-based simulations, now including each failure_penalty:
            for (loc_idx, loc), H, fp, cap, th, wth in product(
                enumerate(self.locations),
                self.horizons,
                self.failure_penalties,
                self.config["battery_capacities"],
                thresholds,
                wind_thresholds,
            ):
                factory = _factory_for(start_dt, loc_idx, loc, H, fp, None)
                params.append((factory, "threshold", cap, th, wth))

            # 2) Optimal-policy simulations, also over each failure_penalty:
            if self.config.get("include_optimal", True):
                for (loc_idx, loc), H, fp, cap in product(
                    enumerate(self.locations),
                    self.horizons,
                    self.failure_penalties,
                    self.config["battery_capacities"],
                ):
                    factory = _factory_for(start_dt, loc_idx, loc, H, fp, self.config_basename)
                    params.append((factory, "optimal", cap, None, None))

        return params


    def run(self, use_multiprocessing: bool = False) -> None:
        param_list = self._build_param_list()

        def create_task(args):
            factory, sim_type, cap, th, wth = args
            return factory.create_simulation(
                sim_type=sim_type,
                cap=cap,
                threshold=th,
                wind_threshold=wth,
                save_states=self.config.get("save_states", False),
                full_history_episodes=self.config.get("full_history_episodes"),
            )

        if use_multiprocessing:
            with multiprocessing.Pool() as pool:
                sims = pool.map(create_task, param_list)
        else:
            sims = [create_task(p) for p in param_list]

        print(f"Created {len(sims)} simulation objects.")
        manager = SimulationRunManager(
            episodes_per_simulation=self.config.get("episodes", 3000),
            storage_dir=self.config.get("storage_dir", "."),
            sim_name_prefix=self.config_basename
        )
        manager.run_simulations(sims, use_multiprocessing=use_multiprocessing)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run simulations from a YAML config."
    )
    parser.add_argument(
        "-c", "--config", default="config.yaml",
        help="YAML config file path"
    )
    parser.add_argument(
        "-p", "--parallel", action="store_true",
        help="Enable multiprocessing"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    runner = YAMLSimulationRunner(args.config)
    runner.run(use_multiprocessing=args.parallel)


if __name__ == "__main__":
    main()
