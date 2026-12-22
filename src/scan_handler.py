import math
import threading


class TriangleScan:
    EARTH_RADIUS_METERS = 6_371_000

    def __init__(
        self,
        mavlink,
        point_a,
        point_b,
        point_c,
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
        self.points_gps = (point_a, point_b, point_c)
        self.altitude_meters = altitude_meters
        self.line_spacing_meters = line_spacing_meters
        self.tolerance_meters = tolerance_meters
        self.timeout_seconds = timeout_seconds

        origin_latitude, origin_longitude = point_a
        self.origin = (origin_latitude, origin_longitude)
        self.points_local = tuple(
            self._gps_to_local(latitude, longitude)
            for latitude, longitude in self.points_gps
        )

        first, second, third = self.points_local
        area = (
            (second[0] - first[0]) * (third[1] - first[1])
            - (second[1] - first[1]) * (third[0] - first[0])
        )
        if abs(area) < 1e-9:
            raise ValueError("Triangle points must not be identical or collinear")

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
        points = self.points_local

        start_point = points[1] # point B
        forward_point = points[2] # point C
        sweep_axis = (
            forward_point[0] - start_point[0],
            forward_point[1] - start_point[1],
        )

        sweep_length = math.hypot(*sweep_axis)
        if sweep_length == 0:
            raise ValueError("Triangle points must define a non-zero area")

        scan_unit = (sweep_axis[0] / sweep_length, sweep_axis[1] / sweep_length)
        perpendicular_unit = (-scan_unit[1], scan_unit[0])

        point_a_projection = (
            points[0][0] * perpendicular_unit[0]
            + points[0][1] * perpendicular_unit[1]
        )
        point_b_projection = (
            start_point[0] * perpendicular_unit[0]
            + start_point[1] * perpendicular_unit[1]
        )
        if point_a_projection < point_b_projection:
            perpendicular_unit = (
                -perpendicular_unit[0],
                -perpendicular_unit[1],
            )

        projected = [
            (
                point[0] * scan_unit[0] + point[1] * scan_unit[1],
                point[0] * perpendicular_unit[0] + point[1] * perpendicular_unit[1],
            )
            for point in points
        ]

        min_cross = min(point[1] for point in projected)
        max_cross = max(point[1] for point in projected)

        route_local = []
        cross = projected[1][1]
        reverse = False

        while cross <= max_cross + 1e-9:
            intersections = []
            edges = ((0, 1), (1, 2), (2, 0))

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
                start_scan = min(unique_intersections)
                end_scan = max(unique_intersections)
                if reverse:
                    start_scan, end_scan = end_scan, start_scan

                for scan_coordinate in (start_scan, end_scan):
                    east = scan_coordinate * scan_unit[0] + cross * perpendicular_unit[0]
                    north = scan_coordinate * scan_unit[1] + cross * perpendicular_unit[1]
                    route_local.append((east, north))

            cross += self.line_spacing_meters
            reverse = not reverse

        return [self._local_to_gps(east, north) for east, north in route_local]

    def scan(self, stop_event: threading.Event | None = None):
        route = self.generate_route()
        if not route:
            raise RuntimeError("No valid scan route could be generated")

        self.mavlink.send_text("Starting triangle field scan")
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
                f"Triangle scan waypoint {index} of {len(route)} reached"
            )

        self.mavlink.send_text("Triangle field scan completed")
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

