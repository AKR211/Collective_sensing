from __future__ import annotations

import argparse
import itertools
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from collective_sensing_model import (
    Simulation,
    SimulationConfig,
    StepCue,
    Trajectory,
    pair_geometry,
    wrap_angle,
)


@dataclass
class Protocol:
    theta_pre: float = -math.pi / 2
    theta_post: float = 0.0
    t_pre: float = 50.0
    t_post: float = 600.0
    window_frac: float = 0.25
    record_every: int = 2

    @property
    def duration(self) -> float:
        return self.t_pre + self.t_post

    def cue(self) -> StepCue:
        return StepCue(self.t_pre, self.theta_pre, self.theta_post)

    def overrides(self) -> Dict[str, Any]:
        return {"agents.init_heading": self.theta_pre}


@dataclass
class Thresholds:
    accuracy: float = 0.5
    hold_time: float = 10.0
    false_consensus_polarization: float = 0.7
    false_consensus_angle: float = math.pi / 4


def order_parameter(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean_heading = np.exp(1j * np.asarray(theta, dtype=float)).mean(axis=-1)
    return np.abs(mean_heading), np.angle(mean_heading)


def individual_accuracy(theta: np.ndarray, cue_ref: np.ndarray) -> np.ndarray:
    cue = np.asarray(cue_ref, dtype=float).reshape((-1,) + (1,) * (theta.ndim - 1))
    return np.cos(np.asarray(theta, dtype=float) - cue).mean(axis=-1)


def group_heading_error(theta: np.ndarray, cue_ref: np.ndarray) -> np.ndarray:
    _, heading = order_parameter(theta)
    cue = np.asarray(cue_ref, dtype=float).reshape((-1,) + (1,) * (heading.ndim - 1))
    return wrap_angle(heading - cue)


def timeseries(traj: Trajectory) -> Dict[str, np.ndarray]:
    polarization, group_heading = order_parameter(traj.theta)
    error = group_heading_error(traj.theta, traj.cue_ref)
    cue_agents = np.asarray(traj.cue_ref, dtype=float).reshape((-1, 1, 1))
    cue_replicates = np.asarray(traj.cue_ref, dtype=float).reshape((-1, 1))
    sensing_accuracy = np.cos(np.asarray(traj.phi, dtype=float) - cue_agents).mean(axis=-1)
    pooled_heading = np.angle(np.exp(1j * np.asarray(traj.phi, dtype=float)).mean(axis=-1))
    pooled_accuracy = np.cos(wrap_angle(pooled_heading - cue_replicates))
    return {
        "P": polarization,
        "group_heading": group_heading,
        "group_error": error,
        "A_ind": individual_accuracy(traj.theta, traj.cue_ref),
        "A_grp": np.cos(error),
        "A_sense": sensing_accuracy,
        "A_pool": pooled_accuracy,
    }


def _first_passage_time(t: np.ndarray, series: np.ndarray, threshold: float,
                         t_start: float, hold_records: int) -> np.ndarray:
    start = int(np.searchsorted(t, t_start - 1e-9))
    valid = series[start:] >= threshold
    hold = max(1, int(hold_records))
    result = np.full(series.shape[1:], np.nan)
    if valid.shape[0] < hold:
        return result
    windows = sliding_window_view(valid, hold, axis=0).all(axis=-1) if hold > 1 else valid
    found = windows.any(axis=0)
    first = windows.argmax(axis=0)
    result[found] = (t[start + first] - t_start)[found]
    return result


def _false_consensus(polarization: np.ndarray, error: np.ndarray, threshold: Thresholds) -> np.ndarray:
    return (
        (polarization >= threshold.false_consensus_polarization)
        & (np.abs(error) > threshold.false_consensus_angle)
    )


def _rms_radius(pos: np.ndarray) -> np.ndarray:
    centered = pos - pos.mean(axis=-2, keepdims=True)
    return np.sqrt((centered ** 2).sum(axis=-1).mean(axis=-1))


def _network_summary(pos: np.ndarray, radius: float) -> Tuple[np.ndarray, np.ndarray]:
    n_replicates, n_agents, _ = pos.shape
    mean_degree = np.empty(n_replicates)
    largest_component = np.empty(n_replicates)
    for replicate in range(n_replicates):
        delta = pos[replicate, None, :, :] - pos[replicate, :, None, :]
        distance = np.sqrt((delta ** 2).sum(axis=-1))
        adjacency = (distance < radius) & ~np.eye(n_agents, dtype=bool)
        mean_degree[replicate] = adjacency.sum(axis=1).mean()
        visited = np.zeros(n_agents, dtype=bool)
        largest = 0
        for root in range(n_agents):
            if visited[root]:
                continue
            stack = [root]
            visited[root] = True
            component_size = 0
            while stack:
                node = stack.pop()
                component_size += 1
                for neighbor in np.flatnonzero(adjacency[node] & ~visited):
                    visited[neighbor] = True
                    stack.append(int(neighbor))
            largest = max(largest, component_size)
        largest_component[replicate] = largest / n_agents
    return mean_degree, largest_component


def _window_drift(series: np.ndarray, window: np.ndarray, n_batches: int = 6):
    indices = np.flatnonzero(window)
    shape = series.shape[1:]
    if len(indices) < 2 * n_batches:
        return np.full(shape, np.nan), np.full(shape, np.nan)
    means = np.stack([series[batch].mean(axis=0) for batch in np.array_split(indices, n_batches)])
    half = n_batches // 2
    drift = means[half:].mean(axis=0) - means[:half].mean(axis=0)
    variance = (np.diff(means, axis=0) ** 2).sum(axis=0) / (2.0 * (n_batches - 1))
    standard_error = np.sqrt(2.0 * variance / half)
    return drift, standard_error


def summarize_trajectory(traj: Trajectory, threshold: Optional[Thresholds] = None,
                         t_event: Optional[float] = None, window_frac: float = 0.25) -> pd.DataFrame:
    threshold = threshold or Thresholds()
    if t_event is None:
        t_event = traj.change_times[-1] if traj.change_times else float(traj.t[0])
    record_dt = float(np.median(np.diff(traj.t))) if len(traj.t) > 1 else 1.0
    window_start = t_event + (1.0 - window_frac) * (traj.t[-1] - t_event)
    window = traj.t >= window_start - 1e-9
    series = timeseries(traj)
    false_consensus = _false_consensus(series["P"], series["group_error"], threshold)
    hold_records = max(1, int(math.ceil(threshold.hold_time / record_dt)))
    response_time = _first_passage_time(
        traj.t, series["A_ind"], threshold.accuracy, t_event, hold_records
    ) + traj.meta["dt"]
    drift, drift_se = _window_drift(series["A_ind"], window)
    columns: Dict[str, Any] = {
        "replicate": np.arange(traj.n_replicates),
        "P": series["P"][window].mean(axis=0),
        "A_ind": series["A_ind"][window].mean(axis=0),
        "A_grp": series["A_grp"][window].mean(axis=0),
        "err_abs": np.abs(series["group_error"][window]).mean(axis=0),
        "A_ind_drift": drift,
        "A_ind_drift_se": drift_se,
        "A_ind_drift_excess": np.maximum(np.abs(drift) - 2.0 * drift_se, 0.0),
        "fc": false_consensus[window].mean(axis=0),
        "t_resp": response_time,
        "responded": np.isfinite(response_time),
        "A_sense": series["A_sense"][window].mean(axis=0),
        "A_pool": series["A_pool"][window].mean(axis=0),
        "rms_radius": _rms_radius(traj.pos)[window].mean(axis=0),
    }
    picks = np.flatnonzero(window)[np.linspace(0, window.sum() - 1, min(3, window.sum())).astype(int)]
    summaries = [_network_summary(traj.pos[index], traj.config.social.radius) for index in picks]
    columns["mean_degree"] = np.mean([item[0] for item in summaries], axis=0)
    columns["largest_component"] = np.mean([item[1] for item in summaries], axis=0)
    return pd.DataFrame(columns)


def simulate_pooled_reference(n_agents: int, sigma: float, protocol: Protocol, tau_filter: float,
                              n_replicates: int = 64, seed: int = 0, dt: float = 1.0,
                              threshold: Optional[Thresholds] = None) -> pd.DataFrame:
    threshold = threshold or Thresholds()
    rng_noise, rng_misc = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2)]
    lam = 1.0 if tau_filter <= 0 else 1.0 - math.exp(-dt / tau_filter)
    estimate = np.full(n_replicates, np.exp(1j * protocol.theta_pre), dtype=complex)
    cue = protocol.cue()
    steps = int(round(protocol.duration / dt))
    times = [0.0]
    accuracy = [np.full(n_replicates, np.nan)]
    for step in range(1, steps + 1):
        current_time = step * dt
        cue_direction = cue.reference(current_time)
        noise = sigma * rng_noise.standard_normal((n_replicates, n_agents))
        perceived = wrap_angle(cue_direction + noise)
        estimate = (1.0 - lam) * estimate + lam * np.exp(1j * perceived).mean(axis=-1)
        if step % protocol.record_every == 0:
            times.append(current_time)
            accuracy.append(np.cos(wrap_angle(np.angle(estimate) - cue_direction)))
    times_array = np.asarray(times)
    accuracy_array = np.stack(accuracy)
    window_start = protocol.t_pre + (1.0 - protocol.window_frac) * (times_array[-1] - protocol.t_pre)
    window = times_array >= window_start - 1e-9
    hold_records = max(1, int(math.ceil(threshold.hold_time / (protocol.record_every * dt))))
    response_time = _first_passage_time(
        times_array, accuracy_array, threshold.accuracy, protocol.t_pre, hold_records
    ) + dt
    return pd.DataFrame({
        "replicate": np.arange(n_replicates),
        "A_ind": accuracy_array[window].mean(axis=0),
        "t_resp": response_time,
        "responded": np.isfinite(response_time),
    })


def _censored_median(values: pd.Series) -> float:
    return float(np.median(np.where(np.isnan(values), np.inf, values)))


def aggregate(df: pd.DataFrame, by: Sequence[str], drift_tol: float = 0.03,
              accuracy_threshold: float = 0.5, response_margin: float = 0.1) -> pd.DataFrame:
    metrics = [
        "P", "A_ind", "A_ind_drift", "A_grp", "err_abs", "fc", "A_sense", "A_pool",
        "rms_radius", "mean_degree", "largest_component",
    ]
    grouped = df.groupby(list(by))
    output = grouped[metrics].agg(["mean", "sem"])
    output.columns = ["_".join(column) for column in output.columns]
    output["p_respond"] = grouped["responded"].mean()
    output["t_resp_median"] = grouped["t_resp"].agg(_censored_median)
    output["t_resp_mean"] = grouped["t_resp"].mean()
    output["drift_d90"] = grouped["A_ind_drift"].agg(lambda values: float(np.nanquantile(np.abs(values), 0.9)))
    output["drift_excess_d90"] = grouped["A_ind_drift_excess"].agg(lambda values: float(np.nanquantile(values, 0.9)))
    output["settled"] = output["drift_excess_d90"] <= drift_tol
    output["resp_meaningful"] = output["A_ind_mean"] >= accuracy_threshold + response_margin
    output["n"] = grouped.size()
    return output.reset_index()


def _run_point(config: SimulationConfig, protocol: Protocol, threshold: Thresholds,
               n_replicates: int, seed: int) -> pd.DataFrame:
    config = config.with_overrides(protocol.overrides())
    trajectory = Simulation(config, protocol.cue(), n_replicates, seed).run(
        protocol.duration, record_every=protocol.record_every
    )
    return summarize_trajectory(trajectory, threshold, protocol.t_pre, protocol.window_frac)


def _run_grid_task(args) -> pd.DataFrame:
    config_values, overrides, protocol, threshold, n_replicates, seed = args
    config = SimulationConfig.from_dict(config_values).with_overrides(overrides)
    frame = _run_point(config, protocol, threshold, n_replicates, seed)
    for key, value in overrides.items():
        frame[key.split(".")[-1]] = value
    return frame


def run_grid(config: SimulationConfig, grid: Dict[str, Sequence[Any]], protocol: Protocol,
             threshold: Thresholds, n_replicates: int, seed: int, workers: int = 1,
             label: str = "") -> pd.DataFrame:
    keys = list(grid)
    points = [dict(zip(keys, values)) for values in itertools.product(*(grid[key] for key in keys))]
    seeds = np.random.SeedSequence(seed).generate_state(len(points))
    tasks = [
        (config.to_dict(), point, protocol, threshold, n_replicates, int(point_seed))
        for point, point_seed in zip(points, seeds)
    ]
    frames = []
    start = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for index, frame in enumerate(executor.map(_run_grid_task, tasks), 1):
                frames.append(frame)
                print(f"{label}: {index}/{len(tasks)} ({time.time() - start:.1f}s)", flush=True)
    else:
        for index, task in enumerate(tasks, 1):
            frames.append(_run_grid_task(task))
            print(f"{label}: {index}/{len(tasks)} {task[1]} ({time.time() - start:.1f}s)", flush=True)
    return pd.concat(frames, ignore_index=True)


STAGE1_PRESETS = {
    "full": {
        "n_agents": 50,
        "n_rep": 16,
        "t_post": 600.0,
        "sigmas": [0.6, 1.0, 1.5, 2.0, 2.5],
        "Js": [0, 0.25, 0.5, 1, 2, 4, 8, 16, 32],
        "Ns": [5, 10, 20, 50, 100, 200],
        "size_Js": [0, 2, 8],
        "size_sigma": 1.5,
        "taus": [0, 2, 5, 10, 20, 50, 100, 200],
        "frontier_sigma": 1.5,
        "robust_sigmas": [1.5, 2.5],
        "robust_Js": [0, 1, 2, 4, 8, 16, 32],
        "robust_t_post": 1500.0,
    },
    "quick": {
        "n_agents": 30,
        "n_rep": 8,
        "t_post": 300.0,
        "sigmas": [1.0, 2.0],
        "Js": [0, 1, 4, 16],
        "Ns": [5, 10, 30, 60],
        "size_Js": [0, 4],
        "size_sigma": 1.5,
        "taus": [0, 5, 20, 80],
        "frontier_sigma": 1.0,
        "robust_sigmas": [2.0],
        "robust_Js": [0, 2, 8, 32],
        "robust_t_post": 400.0,
    },
}


def pooled_reference_table(protocol: Protocol, sigmas: Sequence[float], ns: Sequence[int],
                            taus: Sequence[float], n_replicates: int = 64,
                            seed: int = 0, threshold: Optional[Thresholds] = None) -> pd.DataFrame:
    frames = []
    for sigma, n_agents, tau in itertools.product(sigmas, ns, taus):
        frame = simulate_pooled_reference(
            int(n_agents), float(sigma), protocol, float(tau), n_replicates, seed,
            threshold=threshold,
        )
        frame["sigma"] = sigma
        frame["n_agents"] = n_agents
        frame["tau"] = tau
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _warn_unsettled(aggregate_frame: pd.DataFrame, label: str) -> None:
    count = int((~aggregate_frame["settled"]).sum())
    if count:
        print(
            f"WARNING [{label}]: {count}/{len(aggregate_frame)} points did not settle within "
            "the measurement window. Interpret their steady-state values cautiously.",
            flush=True,
        )


def _save_table(frame: pd.DataFrame, output_dir: str, name: str) -> None:
    frame.to_csv(os.path.join(output_dir, f"stage1_{name}.csv"), index=False)


def _finish_figure(fig, path: str) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_social_weight(agg: pd.DataFrame, reference: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    sigmas = sorted(agg["sigma"].unique())
    for index, sigma in enumerate(sigmas):
        color = plt.cm.viridis(index / max(1, len(sigmas) - 1))
        data = agg[agg["sigma"] == sigma].sort_values("J")
        axes[0, 0].errorbar(data["J"], data["A_ind_mean"], data["A_ind_sem"], color=color,
                            marker="o", ms=4, label=f"sigma = {sigma:g}")
        reference_accuracy = reference[reference["sigma"] == sigma]["A_ind"].mean()
        axes[0, 0].axhline(reference_accuracy, color=color, ls="--", lw=1)
        unsettled = data[~data["settled"]]
        axes[0, 0].plot(unsettled["J"], unsettled["A_ind_mean"], "o", mfc="none", mec="red", ms=11, mew=1.5)
        axes[0, 1].errorbar(data["J"], data["P_mean"], data["P_sem"], color=color, marker="o", ms=4)
        axes[1, 0].errorbar(data["J"], data["fc_mean"], data["fc_sem"], color=color, marker="o", ms=4)
        response = data["t_resp_median"].replace(np.inf, np.nan).where(data["resp_meaningful"])
        axes[1, 1].plot(data["J"], response, color=color, marker="o", ms=4)
    titles = [
        "Mean individual accuracy",
        "Polarization",
        "False-consensus fraction",
        "Median response time",
    ]
    for axis, title in zip(axes.ravel(), titles):
        axis.set_xscale("symlog", linthresh=0.25)
        axis.set_xlim(left=0)
        axis.set_xlabel("Social weight J / chi")
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.3)
    axes[1, 1].set_yscale("log")
    axes[0, 0].legend(fontsize=8)
    _finish_figure(fig, path)


def plot_heatmaps(agg: pd.DataFrame, output_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, column, title, color_map in [
        (axes[0], "A_ind_mean", "Mean individual accuracy", "viridis"),
        (axes[1], "t_resp_median", "Median response time", "magma_r"),
    ]:
        values = agg.pivot(index="sigma", columns="J", values=column).replace(np.inf, np.nan)
        settled = agg.pivot(index="sigma", columns="J", values="settled")
        if column.startswith("t_"):
            meaningful = agg.pivot(index="sigma", columns="J", values="resp_meaningful")
            values = values.where(meaningful)
        image = axis.imshow(values.values, origin="lower", aspect="auto", cmap=color_map)
        axis.set_xticks(range(values.shape[1]), [f"{value:g}" for value in values.columns])
        axis.set_yticks(range(values.shape[0]), [f"{value:g}" for value in values.index])
        for (row, col), value in np.ndenumerate(values.values):
            marker = "*" if not settled.values[row, col] else ""
            if np.isnan(value):
                label = "–"
                text_color = "black"
            else:
                label = f"{value:.2f}" if column.startswith("A") else f"{value:.0f}"
                rgba = image.cmap(image.norm(value))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                text_color = "black" if luminance > 0.55 else "white"
            axis.text(col, row, label + marker, ha="center", va="center", fontsize=7, color=text_color)
        axis.set_xlabel("Social weight J / chi")
        axis.set_ylabel("Sensory noise sigma")
        suffix = " (dash = response not reached)" if column.startswith("t_") else ""
        axis.set_title(title + suffix + "; * = not settled", fontsize=9)
        fig.colorbar(image, ax=axis)
    _finish_figure(fig, output_dir)


def plot_order_vs_correctness(replicates: pd.DataFrame, path: str, threshold: Thresholds) -> None:
    fig, axis = plt.subplots(figsize=(6.5, 5.5))
    scatter = axis.scatter(
        replicates["P"], replicates["A_grp"],
        c=np.log10(replicates["J"] + 0.1), s=10, alpha=0.5, cmap="viridis",
    )
    axis.axvspan(
        threshold.false_consensus_polarization,
        1.0,
        ymin=0,
        ymax=(math.cos(threshold.false_consensus_angle) + 1.0) / 2.0,
        color="red",
        alpha=0.08,
        label="False-consensus region",
    )
    axis.set_xlabel("Polarization P")
    axis.set_ylabel("Group-heading accuracy")
    axis.set_xlim(0, 1.02)
    axis.set_ylim(-1.05, 1.05)
    axis.legend(loc="lower left", fontsize=8)
    fig.colorbar(scatter, ax=axis, label="log10(J / chi + 0.1)")
    _finish_figure(fig, path)


def plot_group_size(agg: pd.DataFrame, reference: pd.DataFrame, sigma: float, path: str) -> None:
    fig, axis = plt.subplots(figsize=(7, 5))
    social_weights = sorted(agg["J"].unique())
    for index, social_weight in enumerate(social_weights):
        data = agg[agg["J"] == social_weight].sort_values("n_agents")
        axis.errorbar(
            data["n_agents"], data["A_ind_mean"], data["A_ind_sem"], marker="o", ms=4,
            color=plt.cm.viridis(index / max(1, len(social_weights) - 1)),
            label=f"Interacting group, J / chi = {social_weight:g}",
        )
    unsettled = agg[~agg["settled"]]
    axis.plot(unsettled["n_agents"], unsettled["A_ind_mean"], "o", mfc="none", mec="red", ms=11, mew=1.5,
              label="Not settled")
    pooled = reference.groupby("n_agents")["A_ind"].mean()
    axis.plot(pooled.index, pooled.values, "k--", label="Instantaneous pooled estimator")
    axis.axhline(math.exp(-sigma ** 2 / 2.0), color="gray", ls=":", label="Single sensor")
    axis.set_xscale("log")
    axis.set_xlabel("Group size N")
    axis.set_ylabel("Steady-state mean individual accuracy")
    axis.set_title(f"Group-size dependence, sigma = {sigma:g}")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    _finish_figure(fig, path)


def plot_speed_accuracy(group: pd.DataFrame, reference: pd.DataFrame, sigma: float,
                        n_agents: int, path: str, accuracy_min: float = 0.6) -> None:
    fig, axis = plt.subplots(figsize=(7.5, 5.5))
    for count, style, label in [
        (n_agents, "k-o", f"Ideal pooled estimator, N = {n_agents}"),
        (1, "k:s", "Single individual with temporal integration"),
    ]:
        data = reference[reference["n_agents"] == count].groupby("tau").agg(
            accuracy=("A_ind", "mean"),
            response=("t_resp", _censored_median),
        )
        data = data[data["accuracy"] >= accuracy_min].replace(np.inf, np.nan).dropna().sort_index()
        axis.plot(data["response"], data["accuracy"], style, ms=4, mfc="none", label=label)
        for tau, row in data.iterrows():
            axis.annotate(f"tau={tau:g}", (row["response"], row["accuracy"]), fontsize=6,
                          xytext=(3, 3), textcoords="offset points")
    group_points = group[group["resp_meaningful"]].replace(np.inf, np.nan).dropna(subset=["t_resp_median"])
    axis.plot(group_points["t_resp_median"], group_points["A_ind_mean"], "-", color="C3", alpha=0.5)
    axis.scatter(group_points["t_resp_median"], group_points["A_ind_mean"], color="C3", s=30,
                 label=f"Interacting group, N = {n_agents}", zorder=3)
    for _, row in group_points.iterrows():
        axis.annotate(f"J={row['J']:g}", (row["t_resp_median"], row["A_ind_mean"]), fontsize=6,
                      xytext=(3, -8), textcoords="offset points", color="C3")
    axis.set_xscale("log")
    axis.set_xlabel("Median response time")
    axis.set_ylabel("Steady-state mean individual accuracy")
    axis.set_title(f"Speed-accuracy trade-off, sigma = {sigma:g}")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    _finish_figure(fig, path)


def plot_cohesion_robustness(agg: pd.DataFrame, path: str) -> None:
    sigmas = sorted(agg["sigma"].unique())
    fig, axes = plt.subplots(2, len(sigmas), figsize=(5.5 * len(sigmas), 7), squeeze=False)
    for column, sigma in enumerate(sigmas):
        for model, style, color in [("steering", "-o", "C0"), ("drift", "--s", "C2")]:
            data = agg[(agg["sigma"] == sigma) & (agg["model"] == model)].sort_values("J")
            for row, (metric, label) in enumerate([
                ("A_ind", "Mean individual accuracy"),
                ("fc", "False-consensus fraction"),
            ]):
                axes[row, column].errorbar(
                    data["J"], data[f"{metric}_mean"], data[f"{metric}_sem"],
                    fmt=style, ms=4, color=color, label=model,
                )
            unsettled = data[~data["settled"]]
            axes[0, column].plot(unsettled["J"], unsettled["A_ind_mean"], "o",
                                 mfc="none", mec="red", ms=11, mew=1.5)
        axes[0, column].set_title(f"sigma = {sigma:g}; red = not settled", fontsize=10)
        axes[0, column].legend(title="Cohesion", fontsize=8)
        for row in range(2):
            axes[row, column].set_xscale("symlog", linthresh=0.25)
            axes[row, column].set_xlim(left=0)
            axes[row, column].set_xlabel("Social weight J / chi")
            axes[row, column].grid(alpha=0.3)
            axes[row, column].set_ylabel("Mean individual accuracy" if row == 0 else "False-consensus fraction")
    _finish_figure(fig, path)


def stage1_suite(output_dir: str, preset: str = "full", only: Optional[Sequence[str]] = None,
                 workers: int = 1, seed: int = 0,
                 base_config: Optional[SimulationConfig] = None) -> Dict[str, pd.DataFrame]:
    params = STAGE1_PRESETS[preset]
    experiments = set(only or ("grid", "size", "frontier", "cohesion"))
    if not experiments.issubset({"grid", "size", "frontier", "cohesion"}):
        raise ValueError("Experiments must be grid, size, frontier or cohesion")
    os.makedirs(output_dir, exist_ok=True)
    base_config = base_config or SimulationConfig()
    base_config = base_config.with_overrides({"agents.n_agents": params["n_agents"]})
    protocol = Protocol(t_post=params["t_post"])
    threshold = Thresholds()
    results: Dict[str, pd.DataFrame] = {}

    def save(name: str, frame: pd.DataFrame) -> None:
        _save_table(frame, output_dir, name)
        results[name] = frame

    grid_replicates = None
    grid_aggregate = None
    if experiments & {"grid", "frontier"}:
        print("Experiment: noise x social-weight grid", flush=True)
        grid_replicates = run_grid(
            base_config,
            {"sensing.sigma": params["sigmas"], "social.J": params["Js"]},
            protocol,
            threshold,
            params["n_rep"],
            seed,
            workers,
            "grid",
        )
        save("grid_replicates", grid_replicates)
        grid_aggregate = aggregate(grid_replicates, ["sigma", "J"])
        save("grid", grid_aggregate)
        _warn_unsettled(grid_aggregate, "grid")
        reference = pooled_reference_table(
            protocol, params["sigmas"], [params["n_agents"]], [0.0], seed=seed, threshold=threshold
        )
        save("grid_pooled_reference", reference)
        if "grid" in experiments:
            plot_social_weight(grid_aggregate, reference, os.path.join(output_dir, "stage1_social_weight.png"))
            plot_heatmaps(grid_aggregate, os.path.join(output_dir, "stage1_heatmaps.png"))
            plot_order_vs_correctness(
                grid_replicates, os.path.join(output_dir, "stage1_order_vs_correctness.png"), threshold
            )

    if "size" in experiments:
        print("Experiment: group size", flush=True)
        size_config = base_config.with_overrides({"sensing.sigma": params["size_sigma"]})
        size_replicates = run_grid(
            size_config,
            {"agents.n_agents": params["Ns"], "social.J": params["size_Js"]},
            protocol,
            threshold,
            params["n_rep"],
            seed + 1,
            workers,
            "size",
        )
        save("size_replicates", size_replicates)
        size_aggregate = aggregate(size_replicates, ["n_agents", "J"])
        save("size", size_aggregate)
        _warn_unsettled(size_aggregate, "size")
        size_reference = pooled_reference_table(
            protocol, [params["size_sigma"]], params["Ns"], [0.0], seed=seed, threshold=threshold
        )
        save("size_pooled_reference", size_reference)
        plot_group_size(
            size_aggregate, size_reference, params["size_sigma"],
            os.path.join(output_dir, "stage1_group_size.png"),
        )

    if "frontier" in experiments:
        print("Experiment: speed-accuracy frontier", flush=True)
        if grid_aggregate is None:
            raise RuntimeError("The noise x social-weight grid is required for the frontier")
        sigma = params["frontier_sigma"]
        group_data = aggregate(
            grid_replicates[grid_replicates["sigma"] == sigma], ["sigma", "J"]
        )
        pooled = pooled_reference_table(
            protocol, [sigma], [params["n_agents"]], params["taus"], seed=seed, threshold=threshold
        )
        individual = pooled_reference_table(
            protocol, [sigma], [1], params["taus"], seed=seed, threshold=threshold
        )
        reference = pd.concat([pooled, individual], ignore_index=True)
        save("frontier_reference", reference)
        plot_speed_accuracy(
            group_data, reference, sigma, params["n_agents"],
            os.path.join(output_dir, "stage1_speed_accuracy.png"),
        )

    if "cohesion" in experiments:
        print("Experiment: cohesion robustness", flush=True)
        long_protocol = Protocol(t_post=params["robust_t_post"])
        robustness = run_grid(
            base_config,
            {
                "sensing.sigma": params["robust_sigmas"],
                "social.J": params["robust_Js"],
                "cohesion.model": ["steering", "drift"],
            },
            long_protocol,
            threshold,
            params["n_rep"],
            seed + 3,
            workers,
            "cohesion",
        )
        save("cohesion_replicates", robustness)
        robustness_aggregate = aggregate(robustness, ["sigma", "J", "model"])
        save("cohesion", robustness_aggregate)
        _warn_unsettled(robustness_aggregate, "cohesion")
        plot_cohesion_robustness(
            robustness_aggregate, os.path.join(output_dir, "stage1_cohesion_robustness.png")
        )

    print(f"Results written to {os.path.abspath(output_dir)}", flush=True)
    return results


def _run_validation() -> bool:
    passed = []
    rng = np.random.default_rng(123)
    noise = 1.3 * rng.standard_normal(400_000)
    passed.append(abs(noise.mean()) < 0.02 and abs(noise.std() - 1.3) < 0.02)

    sigma = 1.2
    expected = math.exp(-sigma ** 2 / 2.0)
    config = SimulationConfig().with_overrides({
        "agents.n_agents": 20,
        "social.J": 0.0,
        "sensing.sigma": sigma,
        "cohesion.model": "none",
    })
    trajectory = Simulation(config, StepCue(50.0, 0.5, 0.5), 64, seed=3).run(150.0, record_every=5)
    measured = timeseries(trajectory)["A_ind"][trajectory.t > 50].mean()
    passed.append(abs(measured - expected) < 0.01)

    test_theta = rng.uniform(-np.pi, np.pi, size=(12, 4, 30))
    test_cue = rng.uniform(-np.pi, np.pi, size=12)
    polarization, _ = order_parameter(test_theta)
    accuracy = individual_accuracy(test_theta, test_cue)
    group_accuracy = np.cos(group_heading_error(test_theta, test_cue))
    passed.append(np.allclose(accuracy, polarization * group_accuracy, atol=1e-12))

    no_private_config = SimulationConfig().with_overrides({
        "agents.n_agents": 30,
        "social.chi": 0.0,
        "social.J": 2.0,
    })
    no_private = Simulation(no_private_config, StepCue(0.0, 0.0, 0.0), 32, seed=5).run(160.0, record_every=5)
    no_private_ts = timeseries(no_private)
    no_private_pol = no_private_ts["P"][1:].mean()
    no_private_acc = no_private_ts["A_grp"][1:].mean()
    passed.append(no_private_pol > 0.9 and abs(no_private_acc) < 0.4)

    reproducibility_config = SimulationConfig().with_overrides({"agents.n_agents": 12})
    run_a = Simulation(reproducibility_config, StepCue(10.0, -0.5, 0.0), 3, seed=17).run(30.0)
    run_b = Simulation(reproducibility_config, StepCue(10.0, -0.5, 0.0), 3, seed=17).run(30.0)
    passed.append(np.array_equal(run_a.theta, run_b.theta) and np.array_equal(run_a.pos, run_b.pos))

    motion_config = SimulationConfig().with_overrides({"agents.n_agents": 15, "social.J": 2.0})
    motion = Simulation(motion_config, StepCue(10.0, -0.5, 0.0), 4, seed=21)
    previous_position = motion.pos.copy()
    motion.step()
    displacement = (motion.pos - previous_position) / motion_config.agents.dt
    expected_velocity = motion_config.agents.speed * np.stack(
        [np.cos(motion.theta), np.sin(motion.theta)], axis=-1
    )
    passed.append(np.allclose(displacement, expected_velocity, atol=1e-10))

    t = np.arange(10.0)
    values = np.stack([t, np.where(t == 4, 5.0, 0.0), np.zeros_like(t)], axis=1)
    first = _first_passage_time(t, values, 3.0, 2.0, 1)
    held = _first_passage_time(t, values, 3.0, 2.0, 2)
    passed.append(np.allclose(first[:2], [1.0, 2.0]) and np.isnan(first[2])
                  and np.isnan(held[1]) and np.isnan(held[2]))

    stationary_rng = np.random.default_rng(0)
    time_axis = np.arange(120)
    signs = np.where(np.arange(24) % 2 == 0, 1.0, -1.0)
    stationary = 0.5 + 0.05 * stationary_rng.standard_normal((120, 24))
    opposite = 0.5 + 0.001 * time_axis[:, None] * signs + 0.02 * stationary_rng.standard_normal((120, 24))
    window = np.ones(120, dtype=bool)
    _, stationary_se = _window_drift(stationary, window)
    stationary_drift, _ = _window_drift(stationary, window)
    opposite_drift, opposite_se = _window_drift(opposite, window)
    stationary_d90 = np.nanquantile(np.maximum(np.abs(stationary_drift) - 2 * stationary_se, 0), 0.9)
    opposite_d90 = np.nanquantile(np.maximum(np.abs(opposite_drift) - 2 * opposite_se, 0), 0.9)
    passed.append(stationary_d90 <= 0.03 and opposite_d90 > 0.03)

    labels = ["Independent Gaussian noise", "No-social/no-cohesion analytical limit",
              "A_ind = P x A_grp identity", "Order without private information",
              "Seed reproducibility", "Unit heading vectors", "First-passage and hold logic",
              "Stationarity diagnostic"]
    for label, ok in zip(labels, passed):
        print(f"[{'PASS' if ok else 'FAIL'}] {label}")
    print(f"{sum(passed)}/{len(passed)} checks passed")
    return all(passed)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage I collective-sensing agent-based model")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate")
    stage = commands.add_parser("stage1")
    stage.add_argument("--out", default="stage1_results")
    stage.add_argument("--quick", action="store_true")
    stage.add_argument("--only", default="")
    stage.add_argument("--cohesion", default="steering", choices=["steering", "drift", "none"])
    stage.add_argument("--workers", type=int, default=1)
    stage.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "validate":
        return 0 if _run_validation() else 1
    experiments = [item for item in args.only.split(",") if item] or None
    config = SimulationConfig().with_overrides({"cohesion.model": args.cohesion})
    stage1_suite(
        args.out,
        "quick" if args.quick else "full",
        experiments,
        args.workers,
        args.seed,
        config,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
