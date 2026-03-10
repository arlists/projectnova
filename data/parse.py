"""
Phase 1, Step 2: Parse .replay files into NumPy arrays for training.

Uses boxcars-py (Rust-based, fast) to extract frame-by-frame game state data.
Falls back to carball if boxcars-py is unavailable.

Each replay produces arrays of:
  - states: (T, 35) — per-frame game state
  - metadata: game info (duration, players, scores)

State vector layout (35 floats per frame):
  [0:3]   player position (x, y, z)
  [3:6]   player velocity (vx, vy, vz)
  [6:9]   player rotation (pitch, yaw, roll)
  [9:12]  player angular velocity (wx, wy, wz)
  [12]    player boost amount (0-100)
  [13:16] ball position (x, y, z)
  [16:19] ball velocity (vx, vy, vz)
  [19:22] ball angular velocity (wx, wy, wz)
  [22:25] opponent position (x, y, z)
  [25:28] opponent velocity (vx, vy, vz)
  [28:31] opponent rotation (pitch, yaw, roll)
  [31:34] opponent angular velocity (wx, wy, wz)
  [34]    opponent boost amount (0-100)

Usage:
    python -m data.parse
    python -m data.parse --replay-dir data/replays --output-dir data/parsed --workers 64
"""

from __future__ import annotations

import argparse
import json
import struct
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

# State vector dimensions
PLAYER_STATE_DIM = 13  # pos(3) + vel(3) + rot(3) + angvel(3) + boost(1)
BALL_STATE_DIM = 9     # pos(3) + vel(3) + angvel(3)
STATE_DIM = PLAYER_STATE_DIM + BALL_STATE_DIM + PLAYER_STATE_DIM  # 35


def parse_replay_boxcars(replay_path: Path) -> dict | None:
    """
    Parse a single .replay file using boxcars-py.

    Returns dict with:
        - 'states': np.ndarray of shape (T, 35)
        - 'metadata': dict with game info
    Or None if parsing fails.
    """
    try:
        import boxcars_py
    except ImportError:
        return parse_replay_carball(replay_path)

    try:
        with open(replay_path, "rb") as f:
            replay_bytes = f.read()

        replay = boxcars_py.parse_replay(replay_bytes)

        if replay is None:
            return None

        # Extract network frames into game state arrays
        frames = extract_frames_from_boxcars(replay)
        if frames is None or len(frames) == 0:
            return None

        states = np.array(frames, dtype=np.float32)

        metadata = {
            "file": str(replay_path),
            "num_frames": len(states),
            "duration_seconds": len(states) / 30.0,
        }

        # Extract header properties if available
        if hasattr(replay, "header") and replay.header:
            header = replay.header
            if hasattr(header, "properties"):
                props = header.properties
                metadata.update(extract_header_metadata(props))

        return {"states": states, "metadata": metadata}

    except Exception as e:
        print(f"Failed to parse {replay_path.name}: {e}")
        return None


def extract_frames_from_boxcars(replay) -> list[list[float]]:
    """
    Extract per-frame game state vectors from a boxcars parsed replay.

    Navigates the actor graph to find ball and car rigid body states,
    then assembles the 35-dimensional state vector per frame.
    """
    frames = []

    # Track actor states across frames
    actor_states = {}
    ball_actor_id = None
    car_actor_ids = []

    if not hasattr(replay, "network_frames") or replay.network_frames is None:
        return frames

    network_frames = replay.network_frames.frames

    for frame in network_frames:
        # Process actor updates in this frame
        for updated_actor in frame.updated_actors:
            actor_id = updated_actor.actor_id
            if actor_id not in actor_states:
                actor_states[actor_id] = {}

            # Update actor state with new attribute values
            if hasattr(updated_actor, "attribute"):
                attr = updated_actor.attribute
                actor_states[actor_id].update(parse_actor_attribute(attr))

        # Try to identify ball and car actors from object names
        if hasattr(frame, "new_actors"):
            for new_actor in frame.new_actors:
                name = getattr(new_actor, "name", "") or ""
                obj_name = str(name).lower()
                if "ball" in obj_name:
                    ball_actor_id = new_actor.actor_id
                elif "car" in obj_name and new_actor.actor_id not in car_actor_ids:
                    car_actor_ids.append(new_actor.actor_id)

        # Build state vector if we have enough actors
        state = build_state_vector(actor_states, ball_actor_id, car_actor_ids)
        if state is not None:
            frames.append(state)

    return frames


def parse_actor_attribute(attr) -> dict:
    """Parse a boxcars actor attribute update into a flat dict."""
    result = {}
    if hasattr(attr, "rigid_body"):
        rb = attr.rigid_body
        if hasattr(rb, "location"):
            loc = rb.location
            result["pos"] = [
                getattr(loc, "x", 0.0),
                getattr(loc, "y", 0.0),
                getattr(loc, "z", 0.0)
            ]
        if hasattr(rb, "linear_velocity"):
            vel = rb.linear_velocity
            result["vel"] = [
                getattr(vel, "x", 0.0),
                getattr(vel, "y", 0.0),
                getattr(vel, "z", 0.0)
            ]
        if hasattr(rb, "rotation"):
            rot = rb.rotation
            result["rot"] = [
                getattr(rot, "pitch", 0.0),
                getattr(rot, "yaw", 0.0),
                getattr(rot, "roll", 0.0)
            ]
        if hasattr(rb, "angular_velocity"):
            angvel = rb.angular_velocity
            result["angvel"] = [
                getattr(angvel, "x", 0.0),
                getattr(angvel, "y", 0.0),
                getattr(angvel, "z", 0.0)
            ]
    if hasattr(attr, "boost_amount"):
        result["boost"] = float(attr.boost_amount)
    return result


def build_state_vector(
    actor_states: dict,
    ball_actor_id: int | None,
    car_actor_ids: list[int],
) -> list[float] | None:
    """
    Assemble a 35-dim state vector from tracked actor states.
    Returns None if we don't have enough data yet.
    """
    if ball_actor_id is None or len(car_actor_ids) < 2:
        return None

    ball = actor_states.get(ball_actor_id, {})
    player = actor_states.get(car_actor_ids[0], {})
    opponent = actor_states.get(car_actor_ids[1], {})

    # Need at minimum position data for all actors
    if "pos" not in ball or "pos" not in player or "pos" not in opponent:
        return None

    state = []
    # Player state (13)
    state.extend(player.get("pos", [0, 0, 0]))
    state.extend(player.get("vel", [0, 0, 0]))
    state.extend(player.get("rot", [0, 0, 0]))
    state.extend(player.get("angvel", [0, 0, 0]))
    state.append(player.get("boost", 0.0))
    # Ball state (9)
    state.extend(ball.get("pos", [0, 0, 0]))
    state.extend(ball.get("vel", [0, 0, 0]))
    state.extend(ball.get("angvel", [0, 0, 0]))
    # Opponent state (13)
    state.extend(opponent.get("pos", [0, 0, 0]))
    state.extend(opponent.get("vel", [0, 0, 0]))
    state.extend(opponent.get("rot", [0, 0, 0]))
    state.extend(opponent.get("angvel", [0, 0, 0]))
    state.append(opponent.get("boost", 0.0))

    assert len(state) == STATE_DIM, f"Expected {STATE_DIM}, got {len(state)}"
    return state


def parse_replay_carball(replay_path: Path) -> dict | None:
    """Fallback: parse using carball (slower, Python-based)."""
    try:
        import carball
        from carball.analysis.analysis_manager import AnalysisManager

        analysis = AnalysisManager(str(replay_path))
        analysis.create_analysis()

        df = analysis.get_data_frame()
        if df is None or df.empty:
            return None

        # Extract state arrays from carball DataFrames
        # carball provides per-player and ball data at 30fps
        states = extract_states_from_carball_df(df)
        if states is None:
            return None

        metadata = {
            "file": str(replay_path),
            "num_frames": len(states),
            "duration_seconds": len(states) / 30.0,
            "parser": "carball",
        }

        return {"states": states, "metadata": metadata}

    except ImportError:
        print("Neither boxcars-py nor carball available. Install one:")
        print("  pip install boxcars-py   (recommended, fast)")
        print("  pip install carball      (fallback, slower)")
        return None
    except Exception as e:
        print(f"carball failed on {replay_path.name}: {e}")
        return None


def extract_states_from_carball_df(df) -> np.ndarray | None:
    """Extract (T, 35) state array from carball DataFrame."""
    try:
        players = list(df.columns.get_level_values(0).unique())
        players = [p for p in players if p != "ball"]
        if len(players) < 2:
            return None

        ball = df["ball"]
        p1 = df[players[0]]
        p2 = df[players[1]]

        T = len(df)
        states = np.zeros((T, STATE_DIM), dtype=np.float32)

        # Player 1 state
        for i, col in enumerate(["pos_x", "pos_y", "pos_z"]):
            if col in p1.columns:
                states[:, i] = p1[col].fillna(0).values
        for i, col in enumerate(["vel_x", "vel_y", "vel_z"]):
            if col in p1.columns:
                states[:, 3 + i] = p1[col].fillna(0).values
        for i, col in enumerate(["rot_x", "rot_y", "rot_z"]):
            if col in p1.columns:
                states[:, 6 + i] = p1[col].fillna(0).values
        for i, col in enumerate(["ang_vel_x", "ang_vel_y", "ang_vel_z"]):
            if col in p1.columns:
                states[:, 9 + i] = p1[col].fillna(0).values
        if "boost" in p1.columns:
            states[:, 12] = p1["boost"].fillna(0).values

        # Ball state
        for i, col in enumerate(["pos_x", "pos_y", "pos_z"]):
            if col in ball.columns:
                states[:, 13 + i] = ball[col].fillna(0).values
        for i, col in enumerate(["vel_x", "vel_y", "vel_z"]):
            if col in ball.columns:
                states[:, 16 + i] = ball[col].fillna(0).values
        for i, col in enumerate(["ang_vel_x", "ang_vel_y", "ang_vel_z"]):
            if col in ball.columns:
                states[:, 19 + i] = ball[col].fillna(0).values

        # Player 2 (opponent) state
        for i, col in enumerate(["pos_x", "pos_y", "pos_z"]):
            if col in p2.columns:
                states[:, 22 + i] = p2[col].fillna(0).values
        for i, col in enumerate(["vel_x", "vel_y", "vel_z"]):
            if col in p2.columns:
                states[:, 25 + i] = p2[col].fillna(0).values
        for i, col in enumerate(["rot_x", "rot_y", "rot_z"]):
            if col in p2.columns:
                states[:, 28 + i] = p2[col].fillna(0).values
        for i, col in enumerate(["ang_vel_x", "ang_vel_y", "ang_vel_z"]):
            if col in p2.columns:
                states[:, 31 + i] = p2[col].fillna(0).values
        if "boost" in p2.columns:
            states[:, 34] = p2["boost"].fillna(0).values

        # Filter out frames that are all zeros (bad data)
        valid_mask = np.any(states != 0, axis=1)
        states = states[valid_mask]

        if len(states) < 100:  # less than ~3 seconds of data
            return None

        return states

    except Exception as e:
        print(f"Failed to extract states from carball df: {e}")
        return None


def extract_header_metadata(props) -> dict:
    """Extract useful metadata from replay header properties."""
    meta = {}
    if isinstance(props, dict):
        for key in ["TeamSize", "Team0Score", "Team1Score", "NumFrames", "MapName"]:
            if key in props:
                meta[key.lower()] = props[key]
    return meta


def parse_single_replay(replay_path: Path) -> tuple[Path, dict | None]:
    """Wrapper for parallel execution."""
    result = parse_replay_boxcars(replay_path)
    return (replay_path, result)


def main():
    parser = argparse.ArgumentParser(description="Parse .replay files into NumPy arrays")
    parser.add_argument(
        "--replay-dir", type=Path, default=Path("data/replays"),
        help="Directory containing .replay files"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/parsed"),
        help="Directory to save parsed arrays"
    )
    parser.add_argument(
        "--workers", type=int, default=64,
        help="Number of parallel workers"
    )
    parser.add_argument(
        "--max-replays", type=int, default=None,
        help="Maximum number of replays to parse"
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Collect replay files
    manifest_path = args.replay_dir / "manifest.txt"
    if manifest_path.exists():
        with open(manifest_path) as f:
            replay_paths = [Path(line.strip()) for line in f if line.strip()]
    else:
        replay_paths = sorted(args.replay_dir.rglob("*.replay"))

    if args.max_replays:
        replay_paths = replay_paths[:args.max_replays]

    print(f"Parsing {len(replay_paths)} replays with {args.workers} workers...")

    # Parse in parallel
    all_states = []
    all_metadata = []
    failed = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(parse_single_replay, rp): rp
            for rp in replay_paths
        }

        with tqdm(total=len(replay_paths), desc="Parsing replays") as pbar:
            for future in as_completed(futures):
                replay_path, result = future.result()
                if result is not None:
                    all_states.append(result["states"])
                    all_metadata.append(result["metadata"])
                else:
                    failed += 1
                pbar.update(1)

    print(f"\nParsed: {len(all_states)} replays, Failed: {failed}")

    if not all_states:
        print("ERROR: No replays parsed successfully!")
        return

    # Concatenate all states into one big array
    combined_states = np.concatenate(all_states, axis=0)
    print(f"Total frames: {len(combined_states):,} ({len(combined_states)/30/3600:.1f} hours of gameplay)")

    # Save
    states_path = args.output_dir / "states.npy"
    np.save(states_path, combined_states)
    print(f"States saved to {states_path} ({combined_states.nbytes / 1e9:.2f} GB)")

    # Save per-replay boundaries (for knowing which frames belong to which game)
    boundaries = []
    offset = 0
    for states in all_states:
        boundaries.append({"start": offset, "end": offset + len(states)})
        offset += len(states)

    meta_path = args.output_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump({
            "total_frames": len(combined_states),
            "num_replays": len(all_states),
            "state_dim": STATE_DIM,
            "fps": 30,
            "replay_boundaries": boundaries,
            "replay_metadata": all_metadata,
        }, f, indent=2)
    print(f"Metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
