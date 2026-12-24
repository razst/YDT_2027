import os
import random
import shutil
import subprocess
import time
from pathlib import Path

# from gz.msgs10.boolean_pb2 import Boolean
# from gz.msgs10.entity_factory_pb2 import EntityFactory
# from gz.transport13 import Node

from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.entity_factory_pb2 import EntityFactory
from gz.transport import Node


WORLD_NAME = "field_scan_world"
CREATE_SERVICE = f"/world/{WORLD_NAME}/create"
WORLD_SDF = Path(__file__).with_name("ydt_2027_iris_new.sdf")

MIN_BALLS = 80
MAX_BALLS = 100
SPAWN_INTERVAL_SECONDS = 0
BALL_RADIUS = 0.035
BALL_MASS_KG = 0.10
BALL_INERTIA_KG_M2 = 4.9e-5
MIN_SPACING = 0.4
FIELD_VERTICES = (
    (1.412, 0.890),
    (76.733, 38.251),
    (80.489, 40.268),
    (55.971, 89.229),
    (54.890, 87.622),
)
FIELD_EDGE_MARGIN_METERS = 1.0
EXISTING_BALL_POSITIONS = [
    (18.772, 18.347),
    (25.028, 25.954),
    (34.420, 25.065),
    (39.332, 37.590),
    (49.172, 35.807),
    (33.069, 41.164),
]
BALL_COLORS = {
    "red": (0.95, 0.15, 0.15),
    "blue": (0.15, 0.25, 0.95),
    "white": (0.95, 0.95, 0.95),
}


def random_positions(count: int) -> list[tuple[float, float]]:
    positions = EXISTING_BALL_POSITIONS.copy()
    generated_positions: list[tuple[float, float]] = []
    min_x = min(point[0] for point in FIELD_VERTICES)
    max_x = max(point[0] for point in FIELD_VERTICES)
    min_y = min(point[1] for point in FIELD_VERTICES)
    max_y = max(point[1] for point in FIELD_VERTICES)

    for _ in range(count):
        for _ in range(10_000):
            position = (random.uniform(min_x, max_x), random.uniform(min_y, max_y))
            inside_with_margin = all(
                (end[0] - start[0]) * (position[1] - start[1])
                - (end[1] - start[1]) * (position[0] - start[0])
                >= FIELD_EDGE_MARGIN_METERS
                * ((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2) ** 0.5
                for start, end in zip(
                    FIELD_VERTICES,
                    FIELD_VERTICES[1:] + FIELD_VERTICES[:1],
                )
            )
            if inside_with_margin and all(
                (position[0] - other[0]) ** 2 + (position[1] - other[1]) ** 2
                >= MIN_SPACING**2
                for other in positions
            ):
                positions.append(position)
                generated_positions.append(position)
                break
        else:
            raise RuntimeError(
                "Could not find enough non-overlapping positions inside the field"
            )

    return generated_positions


def ball_sdf(
    name: str,
    position: tuple[float, float],
    color: tuple[float, float, float],
) -> str:
    x, y = position
    red, green, blue = color
    return f"""<sdf version="1.9">
  <model name="{name}">
    <pose>{x:.3f} {y:.3f} {BALL_RADIUS} 0 0 0</pose>
    <link name="link">
      <inertial>
        <mass>{BALL_MASS_KG}</mass>
        <inertia>
          <ixx>{BALL_INERTIA_KG_M2}</ixx>
          <iyy>{BALL_INERTIA_KG_M2}</iyy>
          <izz>{BALL_INERTIA_KG_M2}</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry><sphere><radius>{BALL_RADIUS}</radius></sphere></geometry>
      </collision>
      <visual name="visual">
        <geometry><sphere><radius>{BALL_RADIUS}</radius></sphere></geometry>
        <material>
          <ambient>{red} {green} {blue} 1</ambient>
          <diffuse>{red} {green} {blue} 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""


def wait_for_world(node: Node, process: subprocess.Popen[bytes] | None) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if CREATE_SERVICE in node.service_list():
            return
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"Gazebo exited before service {CREATE_SERVICE} became available"
            )
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for Gazebo service {CREATE_SERVICE}")


def spawn_balls(node: Node) -> None:
    count = random.randint(MIN_BALLS, MAX_BALLS)
    positions = random_positions(count)
    colors = list(BALL_COLORS.items())
    ball_colors = [random.choice(colors) for _ in range(count)]
    ball_colors[0] = ("red", BALL_COLORS["red"])
    run_id = f"{random.getrandbits(32):08x}"
    print(
        f"Spawning {count} balls inside the field left of the first divider.",
        flush=True,
    )

    for index, (position, (color_name, color)) in enumerate(
        zip(positions, ball_colors), start=1
    ):
        name = f"random_ball_{color_name}_{run_id}_{index:02d}"
        request = EntityFactory()
        request.sdf = ball_sdf(name, position, color)

        sent, response = node.request(
            CREATE_SERVICE, request, EntityFactory, Boolean, 5000
        )
        if not sent or not response.data:
            raise RuntimeError(f"Gazebo failed to create {name}")

        print(
            f"Created {name} ({color_name}) at "
            f"x={position[0]:.2f}, y={position[1]:.2f}",
            flush=True,
        )
        if index < count:
            time.sleep(SPAWN_INTERVAL_SECONDS)


def stop_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main() -> None:
    node = Node()
    process: subprocess.Popen[bytes] | None = None

    try:
        if CREATE_SERVICE not in node.service_list():
            gz = shutil.which("gz")
            if gz is None:
                raise RuntimeError("Could not find the Gazebo `gz` command")

            print(f"Starting Gazebo with {WORLD_SDF}", flush=True)
            resource_path = Path(__file__).with_name("models")
            environment: dict[str, str] = {}
            for key, value in os.environ.items():
                if key.startswith("SNAP"):
                    continue
                path_entries = value.split(os.pathsep)
                if any("/snap/" in entry for entry in path_entries):
                    value = os.pathsep.join(
                        entry for entry in path_entries if "/snap/" not in entry
                    )
                    if not value:
                        continue
                environment[key] = value
            existing_resource_path = environment.get("GZ_SIM_RESOURCE_PATH")
            environment["GZ_SIM_RESOURCE_PATH"] = os.pathsep.join(
                path
                for path in (str(resource_path), existing_resource_path)
                if path
            )
            process = subprocess.Popen(
                [gz, "sim", "-v4", "-r", str(WORLD_SDF)],
                cwd=WORLD_SDF.parent,
                env=environment,
            )

        wait_for_world(node, process)
        spawn_balls(node)

        if process is not None:
            print("Balls are ready. Press Ctrl+C to stop Gazebo.", flush=True)
            process.wait()
            if process.returncode:
                raise RuntimeError(f"Gazebo exited with code {process.returncode}")
    except KeyboardInterrupt:
        print("Stopping Gazebo.", flush=True)
    finally:
        if process is not None:
            stop_process(process)


if __name__ == "__main__":
    main()
