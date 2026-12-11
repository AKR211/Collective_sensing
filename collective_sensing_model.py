from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np


def wrap_angle(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class AgentParams:
    n_agents: int = 50
    speed: float = 0.3
    dt: float = 1.0
    relax_time: float = 0.0
    motor_noise: float = 0.0
    init_density: float = 0.8
    init_heading: Union[str, float] = "common"


@dataclass
class SensingParams:
    sigma: float = 1.5


@dataclass
class SocialParams:
    chi: float = 1.0
    J: float = 2.0
    radius: float = 3.0


@dataclass
class CohesionParams:
    model: str = "steering"
    r_rep: float = 1.0
    r_att: float = 15.0
    g_rep: float = 2.0
    g_att: float = 0.7
    k_rep: float = 1.0
    k_att: float = 0.6
    max_speed: float = 1.5


_SECTIONS = {
    "agents": AgentParams,
    "sensing": SensingParams,
    "social": SocialParams,
    "cohesion": CohesionParams,
}


@dataclass
class SimulationConfig:
    agents: AgentParams = field(default_factory=AgentParams)
    sensing: SensingParams = field(default_factory=SensingParams)
    social: SocialParams = field(default_factory=SocialParams)
    cohesion: CohesionParams = field(default_factory=CohesionParams)

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Mapping[str, Any]]) -> "SimulationConfig":
        unknown = set(values) - set(_SECTIONS)
        if unknown:
            raise KeyError(f"Unknown configuration sections: {sorted(unknown)}")
        return cls(**{name: _SECTIONS[name](**values[name]) for name in values})

    def with_overrides(self, overrides: Mapping[str, Any]) -> "SimulationConfig":
        values = self.to_dict()
        for key, value in overrides.items():
            section, separator, name = key.partition(".")
            if not separator or section not in values or name not in values[section]:
                raise KeyError(f"Unknown parameter: {key!r}")
            values[section][name] = value
        return SimulationConfig.from_dict(values)

    def validate(self) -> None:
        a, s, so, co = self.agents, self.sensing, self.social, self.cohesion
        checks = [
            (int(a.n_agents) == a.n_agents and a.n_agents >= 1, "agents.n_agents must be an integer >= 1"),
            (a.speed >= 0, "agents.speed must be >= 0"),
            (a.dt > 0, "agents.dt must be > 0"),
            (a.relax_time >= 0, "agents.relax_time must be >= 0"),
            (a.motor_noise >= 0, "agents.motor_noise must be >= 0"),
            (a.init_density > 0, "agents.init_density must be > 0"),
            (a.init_heading in ("common", "random") or isinstance(a.init_heading, (int, float)),
             "agents.init_heading must be 'common', 'random' or a number"),
            (s.sigma >= 0, "sensing.sigma must be >= 0"),
            (so.chi >= 0 and so.J >= 0, "social.chi and social.J must be >= 0"),
            (so.radius > 0, "social.radius must be > 0"),
            (co.model in ("none", "steering", "drift"), "cohesion.model must be none, steering or drift"),
            (0 < co.r_rep < co.r_att, "cohesion requires 0 < r_rep < r_att"),
            (min(co.g_rep, co.g_att, co.k_rep, co.k_att, co.max_speed) >= 0,
             "cohesion parameters must be >= 0"),
        ]
        for valid, message in checks:
            if not valid:
                raise ValueError(message)


@dataclass
class StepCue:
    t_switch: float = 50.0
    before: Optional[float] = -np.pi / 2
    after: float = 0.0

    def direction(self, t: float, shape: tuple[int, int]) -> np.ndarray:
        angle = self.before if t < self.t_switch else self.after
        if angle is None:
            raise ValueError("Stage I cue-change experiments require a cue before and after the change")
        return np.full(shape, angle, dtype=float)

    def reference(self, t: float) -> float:
        angle = self.before if t < self.t_switch else self.after
        return float("nan") if angle is None else float(angle)

    def changes(self) -> List[float]:
        return [self.t_switch]

    def describe(self) -> Dict[str, Any]:
        return {"type": "step", "t_switch": self.t_switch, "before": self.before, "after": self.after}


@dataclass
class PairGeometry:
    displacement: np.ndarray
    distance: np.ndarray
    unit: np.ndarray
    off_diagonal: np.ndarray


def pair_geometry(pos: np.ndarray) -> PairGeometry:
    displacement = pos[:, None, :, :] - pos[:, :, None, :]
    distance = np.sqrt(np.einsum("rijk,rijk->rij", displacement, displacement))
    unit = displacement / np.where(distance > 0, distance, 1.0)[..., None]
    n = pos.shape[1]
    return PairGeometry(displacement, distance, unit, ~np.eye(n, dtype=bool))


def cohesion_vectors(params: CohesionParams, geom: PairGeometry):
    distance = geom.distance
    rep_zone = (distance < params.r_rep) & geom.off_diagonal
    repulsion = -np.einsum(
        "rij,rijk->rik",
        np.clip(1.0 - distance / params.r_rep, 0.0, None) * rep_zone,
        geom.unit,
    )
    att_zone = (distance < params.r_att) & geom.off_diagonal & ~rep_zone
    counts = np.maximum(att_zone.sum(axis=-1, keepdims=True), 1)
    attraction = np.einsum("rij,rijk->rik", att_zone / counts, geom.unit)
    close = rep_zone.any(axis=-1, keepdims=True)
    return repulsion, attraction, close


@dataclass
class Trajectory:
    t: np.ndarray
    cue_ref: np.ndarray
    meta: Dict[str, Any]
    theta: Optional[np.ndarray] = None
    pos: Optional[np.ndarray] = None
    phi: Optional[np.ndarray] = None

    @property
    def n_records(self) -> int:
        return len(self.t)

    @property
    def n_replicates(self) -> int:
        return int(self.meta["n_replicates"])

    @property
    def n_agents(self) -> int:
        return int(self.meta["config"]["agents"]["n_agents"])

    @property
    def config(self) -> SimulationConfig:
        return SimulationConfig.from_dict(self.meta["config"])

    @property
    def change_times(self) -> List[float]:
        return list(self.meta["cue"].get("change_times", []))

    def save(self, path: str) -> None:
        arrays = {"t": self.t, "cue_ref": self.cue_ref, "meta": np.array(json.dumps(self.meta))}
        for name in ("theta", "pos", "phi"):
            value = getattr(self, name)
            if value is not None:
                arrays[name] = value
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str) -> "Trajectory":
        with np.load(path, allow_pickle=False) as archive:
            return cls(
                t=archive["t"],
                cue_ref=archive["cue_ref"],
                meta=json.loads(str(archive["meta"])),
                theta=archive["theta"] if "theta" in archive else None,
                pos=archive["pos"] if "pos" in archive else None,
                phi=archive["phi"] if "phi" in archive else None,
            )


class Simulation:
    def __init__(self, config: SimulationConfig, cue: StepCue, n_replicates: int = 1,
                 seed: Optional[int] = None):
        config.validate()
        if n_replicates < 1:
            raise ValueError("n_replicates must be >= 1")
        self.config = config
        self.cue = cue
        self.n_replicates = int(n_replicates)
        self.seed = seed
        self.n_agents = config.agents.n_agents
        seed_init, seed_noise, seed_perception, seed_motor = np.random.SeedSequence(seed).spawn(4)
        self.rng_init = np.random.default_rng(seed_init)
        self.rng_noise = np.random.default_rng(seed_noise)
        self.rng_perception = np.random.default_rng(seed_perception)
        self.rng_motor = np.random.default_rng(seed_motor)
        self._initialise()

    def _initialise(self) -> None:
        agents = self.config.agents
        rmax = np.sqrt(self.n_agents / (np.pi * agents.init_density))
        radius = rmax * np.sqrt(self.rng_init.uniform(size=(self.n_replicates, self.n_agents)))
        angle = self.rng_init.uniform(0.0, 2.0 * np.pi, size=(self.n_replicates, self.n_agents))
        self.pos = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)
        if agents.init_heading == "random":
            self.theta = self.rng_init.uniform(-np.pi, np.pi, size=(self.n_replicates, self.n_agents))
        elif agents.init_heading == "common":
            common = self.rng_init.uniform(-np.pi, np.pi, size=(self.n_replicates, 1))
            self.theta = np.repeat(common, self.n_agents, axis=1)
        else:
            self.theta = np.full((self.n_replicates, self.n_agents), float(agents.init_heading))
        self.phi = np.full((self.n_replicates, self.n_agents), np.nan)
        self.t = 0.0

    def _cohesion_steering(self, geom: PairGeometry) -> np.ndarray:
        params = self.config.cohesion
        if params.model != "steering":
            return np.zeros((self.n_replicates, self.n_agents, 2))
        repulsion, attraction, close = cohesion_vectors(params, geom)
        return np.where(close, params.g_rep * repulsion, params.g_att * attraction)

    def _cohesion_drift(self, geom: PairGeometry) -> np.ndarray:
        params = self.config.cohesion
        if params.model != "drift":
            return np.zeros((self.n_replicates, self.n_agents, 2))
        repulsion, attraction, close = cohesion_vectors(params, geom)
        velocity = np.where(close, params.k_rep * repulsion, params.k_att * attraction)
        magnitude = np.linalg.norm(velocity, axis=-1, keepdims=True)
        scale = np.minimum(1.0, params.max_speed / np.where(magnitude > 0, magnitude, 1.0))
        return velocity * scale

    def step(self) -> None:
        agents = self.config.agents
        sensing = self.config.sensing
        social = self.config.social
        geometry = pair_geometry(self.pos)
        new_time = self.t + agents.dt
        true_direction = self.cue.direction(new_time, (self.n_replicates, self.n_agents))
        noise = sensing.sigma * self.rng_noise.standard_normal((self.n_replicates, self.n_agents))
        self.phi = wrap_angle(true_direction + noise)
        kernel = ((geometry.distance < social.radius) & geometry.off_diagonal).astype(float)
        row_sum = kernel.sum(axis=-1, keepdims=True)
        weights = kernel / np.where(row_sum > 0, row_sum, 1.0)
        headings = np.stack([np.cos(self.theta), np.sin(self.theta)], axis=-1)
        sensory_vectors = np.stack([np.cos(self.phi), np.sin(self.phi)], axis=-1)
        social_vectors = np.einsum("rij,rjk->rik", weights, headings)
        decision = social.chi * sensory_vectors + social.J * social_vectors
        decision_norm = np.linalg.norm(decision, axis=-1)
        theta_decision = np.where(
            decision_norm > 1e-12,
            np.arctan2(decision[..., 1], decision[..., 0]),
            self.theta,
        )
        decision_vectors = np.stack([np.cos(theta_decision), np.sin(theta_decision)], axis=-1)
        target = decision_vectors + self._cohesion_steering(geometry)
        target_norm = np.linalg.norm(target, axis=-1)
        theta_target = np.where(
            target_norm > 1e-12,
            np.arctan2(target[..., 1], target[..., 0]),
            self.theta,
        )
        turn_fraction = 1.0 if agents.relax_time == 0 else 1.0 - np.exp(-agents.dt / agents.relax_time)
        theta_new = self.theta + turn_fraction * wrap_angle(theta_target - self.theta)
        if agents.motor_noise > 0:
            theta_new += np.sqrt(2.0 * agents.motor_noise * agents.dt) * self.rng_motor.standard_normal(theta_new.shape)
        self.theta = wrap_angle(theta_new)
        velocity = agents.speed * np.stack([np.cos(self.theta), np.sin(self.theta)], axis=-1)
        self.pos = self.pos + agents.dt * (velocity + self._cohesion_drift(geometry))
        self.t = new_time

    def run(self, duration: float, record_every: int = 1) -> Trajectory:
        if duration < 0 or record_every < 1:
            raise ValueError("duration must be >= 0 and record_every must be >= 1")
        steps = int(round(duration / self.config.agents.dt))
        if not np.isclose(steps * self.config.agents.dt, duration):
            raise ValueError("duration must be an integer multiple of dt")
        times = [self.t]
        cue_ref = [self.cue.reference(self.t)]
        theta_records = [self.theta.astype(np.float32)]
        pos_records = [self.pos.astype(np.float32)]
        phi_records = [self.phi.astype(np.float32)]
        for index in range(1, steps + 1):
            self.step()
            if index % record_every == 0:
                times.append(self.t)
                cue_ref.append(self.cue.reference(self.t))
                theta_records.append(self.theta.astype(np.float32))
                pos_records.append(self.pos.astype(np.float32))
                phi_records.append(self.phi.astype(np.float32))
        meta = {
            "config": self.config.to_dict(),
            "cue": {**self.cue.describe(), "change_times": self.cue.changes()},
            "seed": self.seed,
            "n_replicates": self.n_replicates,
            "record_every": record_every,
            "dt": self.config.agents.dt,
        }
        return Trajectory(
            t=np.asarray(times),
            cue_ref=np.asarray(cue_ref),
            meta=meta,
            theta=np.stack(theta_records),
            pos=np.stack(pos_records),
            phi=np.stack(phi_records),
        )


def simulate(config: SimulationConfig, cue: StepCue, duration: float, n_replicates: int = 1,
             seed: Optional[int] = None, record_every: int = 1) -> Trajectory:
    return Simulation(config, cue, n_replicates, seed).run(duration, record_every)
