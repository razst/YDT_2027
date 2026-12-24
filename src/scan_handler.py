import math
import threading


def generate_triangle_grid_gps(
    point_a,
    point_b,
    point_c,
    spacing_meters=5.5,
):
    """Return GPS points along the triangle edges at the requested spacing."""
    if spacing_meters <= 0:
        raise ValueError("spacing_meters must be positive")

    points_gps = (point_a, point_b, point_c)
    for latitude, longitude in points_gps:
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError("Triangle latitude/longitude is out of range")

    earth_radius_meters = 6_371_000
    origin_latitude, origin_longitude = point_a
    origin_latitude_radians = math.radians(origin_latitude)
    points_local = tuple(
        (
            math.radians(longitude - origin_longitude)
            * earth_radius_meters
            * math.cos(origin_latitude_radians),
            math.radians(latitude - origin_latitude) * earth_radius_meters,
        )
        for latitude, longitude in points_gps
    )

    first, second, third = points_local
    area_twice = (
        (second[0] - first[0]) * (third[1] - first[1])
        - (second[1] - first[1]) * (third[0] - first[0])
    )
    if abs(area_twice) < 1e-9:
        raise ValueError("Triangle points must not be identical or collinear")

    boundary_points = []
    edges = zip(points_local, points_local[1:] + points_local[:1])
    for edge_start, edge_end in edges:
        edge_east = edge_end[0] - edge_start[0]
        edge_north = edge_end[1] - edge_start[1]
        edge_length = math.hypot(edge_east, edge_north)
        segments = math.ceil(edge_length / spacing_meters)

        for index in range(segments):
            fraction = index / segments
            east = edge_start[0] + fraction * edge_east
            north = edge_start[1] + fraction * edge_north
            latitude = origin_latitude + math.degrees(
                north / earth_radius_meters
            )
            longitude = origin_longitude + math.degrees(
                east
                / (earth_radius_meters * math.cos(origin_latitude_radians))
            )
            boundary_points.append((latitude, longitude))

    return boundary_points


class FieldScan:
    EARTH_RADIUS_METERS = 6_371_000

    def __init__(
        self,
        mavlink,
        boundary_points,
        takeoff_point,
        scan_start_point,
        scan_forward_point,
        scan_boundary_points=None,
        altitude_meters=3.0,
        line_spacing_meters=2.0,
        tolerance_meters=0.5,
        timeout_seconds=120,
    ):
        if altitude_meters < 0:
            raise ValueError("altitude_meters must be non-negative")
        if line_spacing_meters <= 0:
            raise ValueError("line_spacing_meters must be positive")
        if tolerance_meters < 0:
            raise ValueError("tolerance_meters must be non-negative")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        self.mavlink = mavlink
        self.boundary_gps = tuple(boundary_points)
        if len(self.boundary_gps) < 3:
            raise ValueError("boundary_points must contain at least three points")
        self.altitude_meters = altitude_meters
        self.line_spacing_meters = line_spacing_meters
        self.tolerance_meters = tolerance_meters
        self.timeout_seconds = timeout_seconds

        origin_latitude, origin_longitude = self.boundary_gps[0]
        self.origin = (origin_latitude, origin_longitude)
        self.boundary_local = tuple(
            self._gps_to_local(latitude, longitude)
            for latitude, longitude in self.boundary_gps
        )
        self.scan_boundary_gps = tuple(
            scan_boundary_points or boundary_points
        )
        if len(self.scan_boundary_gps) < 3:
            raise ValueError("scan_boundary_points must contain at least three points")
        self.scan_boundary_local = tuple(
            self._gps_to_local(latitude, longitude)
            for latitude, longitude in self.scan_boundary_gps
        )
        self.takeoff_local = self._gps_to_local(*takeoff_point)
        self.scan_start_local = self._gps_to_local(*scan_start_point)
        self.scan_forward_local = self._gps_to_local(*scan_forward_point)

        area = sum(
            first[0] * second[1] - second[0] * first[1]
            for first, second in zip(
                self.boundary_local,
                self.boundary_local[1:] + self.boundary_local[:1],
            )
        )
        if abs(area) < 1e-9:
            raise ValueError("Boundary points must enclose a non-zero area")
        if not self._contains_local_point(self.takeoff_local):
            raise ValueError("takeoff_point must be inside the field boundary")
        if not self._contains_local_point(
            self.scan_start_local, self.scan_boundary_local
        ):
            raise ValueError("scan_start_point must be inside the scan boundary")
        if not self._contains_local_point(
            self.scan_forward_local, self.scan_boundary_local
        ):
            raise ValueError("scan_forward_point must be inside the scan boundary")

    def _contains_local_point(self, point, boundary=None):
        east, north = point
        inside = False
        vertices = boundary or self.boundary_local
        for first, second in zip(vertices, vertices[1:] + vertices[:1]):
            edge_east = second[0] - first[0]
            edge_north = second[1] - first[1]
            offset_east = east - first[0]
            offset_north = north - first[1]
            cross = edge_east * offset_north - edge_north * offset_east
            dot = offset_east * edge_east + offset_north * edge_north
            edge_length = math.hypot(edge_east, edge_north)
            edge_length_squared = edge_length**2
            if (
                abs(cross) <= 0.01 * edge_length
                and -0.01 * edge_length <= dot <= edge_length_squared + 0.01 * edge_length
            ):
                return True
            if (first[1] > north) != (second[1] > north):
                crossing_east = (
                    edge_east * (north - first[1]) / edge_north + first[0]
                )
                if east < crossing_east:
                    inside = not inside
        return inside

    def _gps_to_local(self, latitude, longitude):
        origin_latitude, origin_longitude = self.origin
        mean_latitude = math.radians((origin_latitude + latitude) / 2)
        east = (
            math.radians(longitude - origin_longitude)
            * self.EARTH_RADIUS_METERS
            * math.cos(mean_latitude)
        )
        north = (
            math.radians(latitude - origin_latitude)
            * self.EARTH_RADIUS_METERS
        )
        return east, north

    def _local_to_gps(self, east, north):
        origin_latitude, origin_longitude = self.origin
        latitude = origin_latitude + math.degrees(north / self.EARTH_RADIUS_METERS)
        longitude = origin_longitude + math.degrees(
            east
            / (
                self.EARTH_RADIUS_METERS
                * math.cos(math.radians(origin_latitude))
            )
        )
        return latitude, longitude

    def generate_route(self):
        start_point = self.scan_start_local
        forward_point = self.scan_forward_local
        sweep_axis = (
            forward_point[0] - start_point[0],
            forward_point[1] - start_point[1],
        )

        sweep_length = math.hypot(*sweep_axis)
        if sweep_length == 0:
            raise ValueError("Scan start and forward points must be different")

        scan_unit = (sweep_axis[0] / sweep_length, sweep_axis[1] / sweep_length)
        perpendicular_unit = (-scan_unit[1], scan_unit[0])

        projected = [
            (
                point[0] * scan_unit[0] + point[1] * scan_unit[1],
                point[0] * perpendicular_unit[0]
                + point[1] * perpendicular_unit[1],
            )
            for point in self.scan_boundary_local
        ]

        min_cross = min(point[1] for point in projected)
        max_cross = max(point[1] for point in projected)
        start_cross = (
            start_point[0] * perpendicular_unit[0]
            + start_point[1] * perpendicular_unit[1]
        )

        negative_levels = []
        positive_levels = []
        max_steps = math.ceil(
            max(start_cross - min_cross, max_cross - start_cross)
            / self.line_spacing_meters
        )
        for step in range(1, max_steps + 1):
            positive = start_cross + step * self.line_spacing_meters
            negative = start_cross - step * self.line_spacing_meters
            if min_cross < negative < max_cross:
                negative_levels.append(negative)
            if min_cross < positive < max_cross:
                positive_levels.append(positive)

        cross_levels = negative_levels + positive_levels
        route_local = [start_point, forward_point]
        current_point = forward_point

        for cross in cross_levels:
            intersections = []
            edges = tuple(
                (index, (index + 1) % len(projected))
                for index in range(len(projected))
            )

            for first_index, second_index in edges:
                first = projected[first_index]
                second = projected[second_index]

                if abs(second[1] - first[1]) < 1e-9:
                    if abs(first[1] - cross) < 1e-9:
                        intersections.extend((first[0], second[0]))
                elif (first[1] <= cross <= second[1]) or (
                    second[1] <= cross <= first[1]
                ):
                    ratio = (cross - first[1]) / (second[1] - first[1])
                    intersections.append(first[0] + ratio * (second[0] - first[0]))

            unique_intersections = []
            for intersection in intersections:
                if not any(abs(intersection - value) < 1e-9 for value in unique_intersections):
                    unique_intersections.append(intersection)

            if len(unique_intersections) >= 2:
                endpoints = []
                for scan_coordinate in (
                    min(unique_intersections),
                    max(unique_intersections),
                ):
                    east = (
                        scan_coordinate * scan_unit[0]
                        + cross * perpendicular_unit[0]
                    )
                    north = (
                        scan_coordinate * scan_unit[1]
                        + cross * perpendicular_unit[1]
                    )
                    endpoints.append((east, north))

                if math.dist(current_point, endpoints[1]) < math.dist(
                    current_point, endpoints[0]
                ):
                    endpoints.reverse()
                route_local.extend(endpoints)
                current_point = endpoints[1]

        route_gps = [
            self._local_to_gps(east, north)
            for east, north in route_local
        ]
        return [self._local_to_gps(*self.takeoff_local), *route_gps]

    def scan(self, stop_event: threading.Event | None = None):
        route = self.generate_route()
        if not route:
            raise RuntimeError("No valid scan route could be generated")

        self.mavlink.send_text("Starting field polygon scan")
        for index, (latitude, longitude) in enumerate(route, start=1):
            if stop_event is not None and stop_event.is_set():
                return False

            reached = self.mavlink.fly_gps_pos(
                latitude,
                longitude,
                altitude_meters=self.altitude_meters,
                tolerance=self.tolerance_meters,
                timeout=self.timeout_seconds,
                stop_event=stop_event,
            )
            if stop_event is not None and stop_event.is_set():
                return False
            if reached is False:
                return False

            self.mavlink.send_text(
                f"Left-side scan waypoint {index} of {len(route)} reached"
            )

        self.mavlink.send_text("Field polygon scan completed")
        return True

    def execute(self, stop_event: threading.Event | None = None):
        from mavLink_handler import FlightMode

        self.mavlink.change_flight_mode(FlightMode.GUIDED)
        if not self.mavlink.is_armed():
            self.mavlink.arm()
        self.mavlink.wait_for_arm_state(True, timeout=30)
        self.mavlink.takeoff(
            self.altitude_meters,
            wait_until_reached=True,
            tolerance=0.2,
            timeout=120,
        )
        return self.scan(stop_event=stop_event)


POINT_A = (32.143278, 34.914407)
POINT_B = (32.143614, 34.915207)
POINT_C = (32.144058, 34.914975)
POINT_D = (32.144311, 34.915176)
POINT_E = (32.143951, 34.915948)
POINT_F = (32.143687, 34.915359)

FIELD_BOUNDARY = (POINT_A, POINT_C, POINT_D, POINT_E, POINT_B)
LEFT_DIVIDER_BOTTOM = (32.143632142, 34.915246891)
LEFT_DIVIDER_TOP = (32.144072455, 34.914986484)
LEFT_SCAN_BOUNDARY = (
    POINT_A,
    POINT_B,
    LEFT_DIVIDER_BOTTOM,
    LEFT_DIVIDER_TOP,
    POINT_C,
)
SCAN_START = POINT_B
SCAN_FORWARD = POINT_C
TAKEOFF_POINT = POINT_F

