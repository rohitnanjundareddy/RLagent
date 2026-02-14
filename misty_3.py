# import requests
# import json
# import time
#
#
# class SimpleMistyController:
#     def __init__(self, robot_ip):
#         self.base_url = f"http://{robot_ip}/api"
#         self.locations = {}
#         self.position = {"x": 0.0, "y": 0.0, "heading": 0.0}  # Track position
#         self.path_history = []  # Track movement history
#
#     def move(self, linear, angular, duration=1.0):
#         """Move the robot and update position"""
#         requests.post(f"{self.base_url}/drive", json={
#             "LinearVelocity": linear,
#             "AngularVelocity": angular
#         })
#         time.sleep(duration)
#         requests.post(f"{self.base_url}/drive", json={
#             "LinearVelocity": 0,
#             "AngularVelocity": 0
#         })
#
#         # Update position estimate (dead reckoning)
#         if linear != 0:
#             # Rough estimate: speed 30 ≈ 0.5 m/s
#             distance = (linear / 30.0) * 0.5 * duration
#             self.position["x"] += distance * (3.14159 / 180) * self.position["heading"]
#             self.position["y"] += distance * (3.14159 / 180) * (90 - self.position["heading"])
#
#         if angular != 0:
#             # Rough estimate: angular 30 ≈ 45 degrees/second
#             angle_change = (angular / 30.0) * 45 * duration
#             self.position["heading"] += angle_change
#             # Keep heading in 0-360 range
#             self.position["heading"] = self.position["heading"] % 360
#
#         # Record this movement
#         self.path_history.append({
#             "x": self.position["x"],
#             "y": self.position["y"],
#             "heading": self.position["heading"],
#             "timestamp": time.time()
#         })
#
#     def forward(self):
#         """Move forward for 1 second"""
#         print("Moving forward...")
#         self.move(30, 0, 1.0)
#
#     def back(self):
#         """Move backward for 1 second"""
#         print("Moving backward...")
#         self.move(-30, 0, 1.0)
#
#     def left(self):
#         """Turn left"""
#         print("Turning left...")
#         self.move(0, 30, 0.8)
#
#     def right(self):
#         """Turn right"""
#         print("Turning right...")
#         self.move(0, -30, 0.8)
#
#     def get_distances(self):
#         """Get current sensor distances"""
#         try:
#             response = requests.get(f"{self.base_url}/sensors/tof")
#             data = response.json()
#             distances = {}
#             for sensor in data:
#                 name = sensor.get("sensorName", "")
#                 dist = sensor.get("distanceInMeters", None)
#                 distances[name] = dist
#             return distances
#         except:
#             return {}
#
#     def save_location(self, name):
#         """Save current location with sensor readings and position"""
#         distances = self.get_distances()
#         self.locations[name] = {
#             "position": {
#                 "x": self.position["x"],
#                 "y": self.position["y"],
#                 "heading": self.position["heading"]
#             },
#             "distances": distances,
#             "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
#         }
#         print(f"✓ Location '{name}' saved!")
#         print(
#             f"  Position: x={self.position['x']:.2f}m, y={self.position['y']:.2f}m, heading={self.position['heading']:.1f}°")
#         print(f"  Sensors: {distances}")
#
#     def save_map(self, filename="misty_map.json"):
#         """Save all locations and path to file"""
#         map_data = {
#             "locations": self.locations,
#             "path_history": self.path_history,
#             "final_position": self.position,
#             "total_distance": self.calculate_total_distance()
#         }
#         with open(filename, 'w') as f:
#             json.dump(map_data, f, indent=2)
#         print(f"\n✓ Map saved to {filename}")
#         print(f"  Total locations: {len(self.locations)}")
#         print(f"  Path points tracked: {len(self.path_history)}")
#         print(f"  Total distance traveled: {map_data['total_distance']:.2f}m")
#
#     def calculate_total_distance(self):
#         """Calculate total distance traveled"""
#         total = 0.0
#         for i in range(1, len(self.path_history)):
#             prev = self.path_history[i - 1]
#             curr = self.path_history[i]
#             dx = curr["x"] - prev["x"]
#             dy = curr["y"] - prev["y"]
#             total += (dx ** 2 + dy ** 2) ** 0.5
#         return total
#
#
# def main():
#     # Get Misty's IP
#     robot_ip = input("Enter Misty's IP address: ").strip()
#     if not robot_ip:
#         robot_ip = "192.168.1.100"  # Default
#
#     misty = SimpleMistyController(robot_ip)
#
#     print("\n=== Simple Misty Mapper ===")
#     print("Commands:")
#     print("  forward (or f) - Move forward")
#     print("  back (or b)    - Move backward")
#     print("  left (or l)    - Turn left")
#     print("  right (or r)   - Turn right")
#     print("  save <name>    - Save current location")
#     print("  quit (or q)    - Save map and exit")
#     print()
#
#     # Main control loop
#     while True:
#         cmd = input("Command: ").strip().lower()
#
#         if cmd in ['forward', 'f']:
#             misty.forward()
#
#         elif cmd in ['back', 'b']:
#             misty.back()
#
#         elif cmd in ['left', 'l']:
#             misty.left()
#
#         elif cmd in ['right', 'r']:
#             misty.right()
#
#         elif cmd.startswith('save '):
#             location_name = cmd[5:].strip()
#             if location_name:
#                 misty.save_location(location_name)
#             else:
#                 print("Please provide a name: save <name>")
#
#         elif cmd in ['quit', 'q']:
#             print("\nSaving map and exiting...")
#             misty.save_map()
#             print("\n=== Saved Locations ===")
#             for name in misty.locations:
#                 print(f"  - {name}")
#             break
#
#         elif cmd == '':
#             continue
#
#         else:
#             print("Unknown command. Try: forward, back, left, right, save <name>, quit")
#
#
# if __name__ == "__main__":
#     main()


import requests
import time


class MistySLAMController:
    def __init__(self, robot_ip):
        self.base_url = f"http://{robot_ip}/api"
        self.current_map = None

    # ============ SLAM Mapping Functions ============

    def start_mapping(self):
        """Start SLAM mapping on Misty (stores on robot)"""
        print("🗺️  Starting SLAM mapping on Misty...")
        response = requests.post(f"{self.base_url}/slam/map/start")
        if response.status_code == 200:
            print("✓ SLAM mapping started!")
            return True
        else:
            print(f"✗ Failed to start mapping: {response.text}")
            return False

    def stop_mapping(self):
        """Stop SLAM mapping and save to robot"""
        print("🛑 Stopping SLAM mapping...")
        response = requests.post(f"{self.base_url}/slam/map/stop")
        if response.status_code == 200:
            print("✓ SLAM mapping stopped and saved on Misty!")
            return True
        else:
            print(f"✗ Failed to stop mapping: {response.text}")
            return False

    def get_slam_status(self):
        """Check if SLAM is currently running"""
        response = requests.get(f"{self.base_url}/slam/status")
        if response.status_code == 200:
            data = response.json()
            return data
        return None

    def list_maps(self):
        """List all maps stored on Misty"""
        response = requests.get(f"{self.base_url}/slam/map")
        if response.status_code == 200:
            maps = response.json()
            print("\n=== Maps on Misty ===")
            if maps:
                for map_info in maps:
                    print(f"  - {map_info}")
            else:
                print("  No maps saved yet")
            return maps
        return []

    def get_current_map(self):
        """Get the current active map"""
        response = requests.get(f"{self.base_url}/slam/map/current")
        if response.status_code == 200:
            return response.json()
        return None

    # ============ Movement Functions ============

    def move(self, linear, angular, duration=1.0):
        """Move the robot"""
        requests.post(f"{self.base_url}/drive", json={
            "LinearVelocity": linear,
            "AngularVelocity": angular
        })
        time.sleep(duration)
        requests.post(f"{self.base_url}/drive", json={
            "LinearVelocity": 0,
            "AngularVelocity": 0
        })

    def forward(self):
        """Move forward"""
        print("Moving forward...")
        self.move(30, 0, 1.0)

    def back(self):
        """Move backward"""
        print("Moving backward...")
        self.move(-30, 0, 1.0)

    def left(self):
        """Turn left"""
        print("Turning left...")
        self.move(0, 30, 0.8)

    def right(self):
        """Turn right"""
        print("Turning right...")
        self.move(0, -30, 0.8)

    # ============ Pose/Location Functions ============

    def get_pose(self):
        """Get Misty's current pose (position from SLAM)"""
        response = requests.get(f"{self.base_url}/slam/pose")
        if response.status_code == 200:
            pose = response.json()
            return pose
        return None

    def show_pose(self):
        """Display current pose"""
        pose = self.get_pose()
        if pose:
            print(f"\n📍 Current Pose:")
            print(f"  X: {pose.get('x', 'N/A')}")
            print(f"  Y: {pose.get('y', 'N/A')}")
            print(f"  Yaw: {pose.get('yaw', 'N/A')}°")
        else:
            print("Could not get pose (SLAM may not be running)")


def main():
    # Get Misty's IP
    robot_ip = input("Enter Misty's IP address: ").strip()
    if not robot_ip:
        robot_ip = "192.168.1.100"  # Default

    misty = MistySLAMController(robot_ip)

    print("\n=== Misty SLAM Mapper ===")

    # Check existing maps
    print("\nChecking existing maps on Misty...")
    misty.list_maps()

    # Start SLAM mapping
    start = input("\nStart new SLAM mapping? (yes/no): ").strip().lower()
    if start == 'yes':
        if not misty.start_mapping():
            print("Failed to start mapping. Exiting.")
            return
        time.sleep(2)  # Give SLAM time to initialize

    print("\n=== Control Commands ===")
    print("  forward (or f) - Move forward")
    print("  back (or b)    - Move backward")
    print("  left (or l)    - Turn left")
    print("  right (or r)   - Turn right")
    print("  pose           - Show current position")
    print("  status         - Show SLAM status")
    print("  quit (or q)    - Stop mapping and exit")
    print()

    # Main control loop
    while True:
        cmd = input("Command: ").strip().lower()

        if cmd in ['forward', 'f']:
            misty.forward()

        elif cmd in ['back', 'b']:
            misty.back()

        elif cmd in ['left', 'l']:
            misty.left()

        elif cmd in ['right', 'r']:
            misty.right()

        elif cmd == 'pose':
            misty.show_pose()

        elif cmd == 'status':
            status = misty.get_slam_status()
            if status:
                print(f"\n🗺️  SLAM Status:")
                print(f"  {status}")
            else:
                print("Could not get SLAM status")

        elif cmd in ['quit', 'q']:
            print("\n🛑 Stopping SLAM mapping...")
            misty.stop_mapping()
            print("\nMap saved on Misty robot!")
            print("\nFinal maps on Misty:")
            misty.list_maps()
            break

        elif cmd == '':
            continue

        else:
            print("Unknown command. Try: forward, back, left, right, pose, status, quit")


if __name__ == "__main__":
    main()