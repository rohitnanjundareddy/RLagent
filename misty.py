# import requests
# import time
#
# # Replace with your Misty's IP address
# MISTY_IP = "192.168.0.194"  # Update this with your actual IP
# BASE_URL = f"http://{MISTY_IP}/api"
#
#
# def drive_distance(linear_velocity, duration):
#     """
#     Drive Misty forward
#     linear_velocity: speed in mm/s (positive = forward)
#     duration: time to drive in seconds
#     """
#     url = f"{BASE_URL}/drive"
#     payload = {
#         "LinearVelocity": linear_velocity,
#         "AngularVelocity": 0
#     }
#
#     # Start driving
#     response = requests.post(url, json=payload)
#     print(f"Driving... Status: {response.status_code}")
#
#     # Drive for specified duration
#     time.sleep(duration)
#
#     # Stop
#     stop_driving()
#
#
# def turn_around():
#     """Turn Misty 180 degrees"""
#     url = f"{BASE_URL}/drive"
#     payload = {
#         "LinearVelocity": 0,
#         "AngularVelocity": 50  # Positive = counter-clockwise
#     }
#
#     print("Turning around 180 degrees...")
#     response = requests.post(url, json=payload)
#
#     # Turn for approximately 180 degrees
#     # Adjust this timing based on your surface (3.6 seconds is approximate)
#     time.sleep(3.6)
#
#     stop_driving()
#     time.sleep(0.5)  # Brief pause after turning
#
#
# def stop_driving():
#     """Stop Misty's movement"""
#     url = f"{BASE_URL}/drive/stop"
#     response = requests.post(url)
#
#
# def main():
#     print("Starting navigation sequence...")
#
#     # Calculate duration needed for 2 meters
#     # Using a moderate speed of 200 mm/s (0.2 m/s)
#     speed = 200  # mm/s
#     distance = 2000  # 2 meters in mm
#     duration = distance / speed  # 10 seconds
#
#     print(f"Moving forward 2 meters...")
#     drive_distance(speed, duration)
#
#     # Pause briefly
#     time.sleep(1)
#
#     # Turn around 180 degrees
#     turn_around()
#
#     print(f"Returning to start position...")
#     drive_distance(speed, duration)  # Drive forward again (now facing back)
#
#     print("Navigation complete!")
#
#
# if __name__ == "__main__":
#     main()


import requests
import time
import json

# Replace with your Misty's IP address
MISTY_IP = "192.168.1.118"  # Update this with your actual IP
BASE_URL = f"http://{MISTY_IP}/api"


# ==========================
# SLAM MAPPING FUNCTIONS
# ==========================

def start_mapping():
    """Start SLAM mapping - Misty will create a map as she moves"""
    url = f"{BASE_URL}/slam/map/start"
    response = requests.post(url)
    print(f"Started mapping: {response.status_code}")
    if response.status_code == 200:
        print("✓ Mapping started! Drive Misty around to create the map.")
    return response.json()


def stop_mapping():
    """Stop SLAM mapping"""
    url = f"{BASE_URL}/slam/map/stop"
    response = requests.post(url)
    print(f"Stopped mapping: {response.status_code}")
    return response.json()


def get_current_map():
    """Get the current SLAM map"""
    url = f"{BASE_URL}/slam/map"
    response = requests.get(url)
    if response.status_code == 200:
        print("✓ Map retrieved successfully")
        return response.json()
    else:
        print(f"Failed to get map: {response.status_code}")
        return None


def get_slam_status():
    """Check SLAM system status"""
    url = f"{BASE_URL}/slam/status"
    response = requests.get(url)
    if response.status_code == 200:
        status = response.json()
        print(f"SLAM Status: {json.dumps(status, indent=2)}")
        return status
    return None


def start_tracking():
    """Start SLAM tracking (for navigation on existing map)"""
    url = f"{BASE_URL}/slam/track/start"
    response = requests.post(url)
    print(f"Started tracking: {response.status_code}")
    return response.json()


def stop_tracking():
    """Stop SLAM tracking"""
    url = f"{BASE_URL}/slam/track/stop"
    response = requests.post(url)
    print(f"Stopped tracking: {response.status_code}")
    return response.json()


def get_slam_path():
    """Get the current path/pose from SLAM"""
    url = f"{BASE_URL}/slam/path"
    response = requests.get(url)
    if response.status_code == 200:
        return response.json()
    return None


# ==========================
# NAVIGATION FUNCTIONS
# ==========================

def drive_to_coordinates(x, y):
    """
    Navigate to specific coordinates on the map
    x, y: coordinates in meters relative to map origin
    """
    url = f"{BASE_URL}/drive/coordinates"
    payload = {
        "X": x,
        "Y": y
    }
    response = requests.post(url, json=payload)
    print(f"Driving to coordinates ({x}, {y}): {response.status_code}")
    return response.json()


def follow_path(waypoints):
    """
    Follow a path of waypoints
    waypoints: list of (x, y) tuples
    """
    url = f"{BASE_URL}/drive/path"
    # Convert waypoints to the format Misty expects
    path = [{"X": x, "Y": y} for x, y in waypoints]
    payload = {"Path": path}

    response = requests.post(url, json=payload)
    print(f"Following path: {response.status_code}")
    return response.json()


def get_slam_pose():
    """Get Misty's current position and orientation"""
    url = f"{BASE_URL}/slam/pose"
    response = requests.get(url)
    if response.status_code == 200:
        pose = response.json()
        print(f"Current position - X: {pose.get('x', 'N/A')}, Y: {pose.get('y', 'N/A')}, Yaw: {pose.get('yaw', 'N/A')}")
        return pose
    return None


def reset_slam():
    """Reset SLAM system"""
    url = f"{BASE_URL}/slam/reset"
    response = requests.post(url)
    print(f"SLAM reset: {response.status_code}")
    return response.json()


# ==========================
# EXAMPLE WORKFLOWS
# ==========================

def create_map_workflow():
    """
    Workflow 1: Create a new map
    Drive Misty around manually or with simple commands while mapping
    """
    print("\n=== CREATING NEW MAP ===")

    # Start mapping
    start_mapping()
    time.sleep(2)

    # Start tracking so Misty knows where she is
    start_tracking()

    print("\nNow drive Misty around your space for 2-3 minutes.")
    print("You can use the Misty app or simple drive commands.")
    print("Press Ctrl+C when done exploring...\n")

    try:
        # Simple exploration pattern (optional)
        # Drive in a square pattern
        for i in range(4):
            drive_forward(200, 5)  # 1 meter forward
            time.sleep(1)
            turn_degrees(90)  # Turn 90 degrees
            time.sleep(1)

        # Keep mapping for a bit
        time.sleep(10)

    except KeyboardInterrupt:
        print("\nMapping interrupted by user")

    # Stop mapping
    stop_tracking()
    stop_mapping()

    # Get the map
    print("\nRetrieving map...")
    map_data = get_current_map()

    print("\n✓ Map created! The map is now stored on Misty.")
    print("You can now use navigation commands with this map.")


def navigate_with_saved_map():
    """
    Workflow 2: Navigate using an existing map
    """
    print("\n=== NAVIGATING WITH SAVED MAP ===")

    # Start tracking on the existing map
    start_tracking()
    time.sleep(2)

    # Check current position
    print("\nCurrent position:")
    get_slam_pose()

    # Navigate to a point 2 meters forward
    print("\nNavigating to (2.0, 0.0)...")
    drive_to_coordinates(2.0, 0.0)

    # Wait for navigation to complete
    time.sleep(15)

    # Check position again
    print("\nPosition after navigation:")
    get_slam_pose()

    # Return to origin
    print("\nReturning to origin (0.0, 0.0)...")
    drive_to_coordinates(0.0, 0.0)

    time.sleep(15)

    # Stop tracking
    stop_tracking()
    print("\n✓ Navigation complete!")


def follow_path_workflow():
    """
    Workflow 3: Follow a predefined path
    """
    print("\n=== FOLLOWING PREDEFINED PATH ===")

    start_tracking()
    time.sleep(2)

    # Define a rectangular path (in meters)
    waypoints = [
        (0.0, 0.0),  # Start
        (2.0, 0.0),  # 2m forward
        (2.0, 1.0),  # 1m to the right
        (0.0, 1.0),  # 2m back
        (0.0, 0.0)  # Return to start
    ]

    print(f"\nFollowing path with {len(waypoints)} waypoints...")
    follow_path(waypoints)

    # Monitor progress
    for i in range(30):  # Check for 30 seconds
        time.sleep(1)
        pose = get_slam_pose()
        if pose:
            print(f"Progress: X={pose.get('x', 0):.2f}, Y={pose.get('y', 0):.2f}")

    stop_tracking()
    print("\n✓ Path following complete!")


# ==========================
# HELPER FUNCTIONS
# ==========================

def drive_forward(speed, duration):
    """Simple forward drive"""
    url = f"{BASE_URL}/drive"
    payload = {"LinearVelocity": speed, "AngularVelocity": 0}
    requests.post(url, json=payload)
    time.sleep(duration)
    requests.post(f"{BASE_URL}/drive/stop")


def turn_degrees(degrees):
    """Turn a specific number of degrees"""
    # Approximate: 50 angular velocity for ~50 degrees per second
    angular_velocity = 50 if degrees > 0 else -50
    duration = abs(degrees) / 50

    url = f"{BASE_URL}/drive"
    payload = {"LinearVelocity": 0, "AngularVelocity": angular_velocity}
    requests.post(url, json=payload)
    time.sleep(duration)
    requests.post(f"{BASE_URL}/drive/stop")


# ==========================
# MAIN MENU
# ==========================

def main():
    print("=" * 50)
    print("MISTY2 SLAM NAVIGATION SYSTEM")
    print("=" * 50)

    while True:
        print("\nChoose an option:")
        print("1. Create a new map")
        print("2. Navigate with saved map (go forward 2m and back)")
        print("3. Follow a predefined path")
        print("4. Check SLAM status")
        print("5. Get current position")
        print("6. Reset SLAM")
        print("0. Exit")

        choice = input("\nEnter choice (0-6): ").strip()

        if choice == "1":
            create_map_workflow()
        elif choice == "2":
            navigate_with_saved_map()
        elif choice == "3":
            follow_path_workflow()
        elif choice == "4":
            get_slam_status()
        elif choice == "5":
            start_tracking()
            time.sleep(1)
            get_slam_pose()
            stop_tracking()
        elif choice == "6":
            reset_slam()
            print("SLAM has been reset. You'll need to create a new map.")
        elif choice == "0":
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()