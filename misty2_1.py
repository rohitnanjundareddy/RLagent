"""
Misty2 SLAM Diagnostic Tool
Check current position, map details, and coordinate system
"""

import requests
import json

# Replace with your Misty's IP
MISTY_IP = "192.168.0.194"
MAP_NAME = "Map_20251031_22.37.45.UTC"


def get(endpoint):
    """Make GET request to Misty API"""
    url = f"http://{MISTY_IP}{endpoint}"
    resp = requests.get(url)
    resp.raise_for_status()
    return resp.json()


def post(endpoint, json_data=None):
    """Make POST request to Misty API"""
    url = f"http://{MISTY_IP}{endpoint}"
    resp = requests.post(url, json=json_data)
    resp.raise_for_status()
    return resp.json()


def main():
    print("="*70)
    print("MISTY2 SLAM DIAGNOSTIC TOOL")
    print("="*70)

    try:
        # Load the map
        print(f"\n1. Loading map: {MAP_NAME}")
        resp = post("/api/slam/map/current", {"key": MAP_NAME})
        print(f"   Result: {resp}")

        # Start tracking
        print("\n2. Starting SLAM tracking...")
        resp = post("/api/slam/track/start")
        print(f"   Result: {resp}")

        import time
        time.sleep(3)

        # Get SLAM status
        print("\n3. Getting SLAM Status...")
        status = get("/api/slam/status")
        print(f"   Full Response:")
        print(json.dumps(status, indent=2))

        # Try to extract pose
        result = status.get("result", {})
        sensor_status = result.get("sensorStatus", {})

        if "slam" in sensor_status:
            slam_data = sensor_status["slam"]
            print(f"\n   SLAM Data Found:")
            print(f"   {json.dumps(slam_data, indent=2)}")

            if "pose" in slam_data:
                pose = slam_data["pose"]
                print(f"\n   📍 CURRENT POSITION:")
                print(f"      X: {pose.get('x', 'N/A')}")
                print(f"      Y: {pose.get('y', 'N/A')}")
                print(f"      Theta: {pose.get('theta', 'N/A')} radians")
        else:
            print("   ⚠️  No SLAM pose data available")

        # Get map information
        print("\n4. Getting Map Information...")
        map_info = get("/api/slam/map")
        print(f"   Map Response:")
        print(json.dumps(map_info, indent=2))

        if "result" in map_info:
            result = map_info["result"]
            if "grid" in result:
                grid = result["grid"]
                print(f"\n   📊 MAP DETAILS:")
                print(f"      Width: {grid.get('width', 'N/A')} cells")
                print(f"      Height: {grid.get('height', 'N/A')} cells")
                print(f"      Meters per cell: {grid.get('metersPerCell', 'N/A')}")
                print(f"      Origin X: {grid.get('originX', 'N/A')}")
                print(f"      Origin Y: {grid.get('originY', 'N/A')}")
                print(f"      Size: {grid.get('size', 'N/A')} total cells")

        # Try getting path to destination
        print(f"\n5. Testing path to (359, 429)...")
        try:
            path_resp = get(f"/api/slam/path?X=359&Y=429")
            print(f"   Path Result: {path_resp}")
        except requests.exceptions.HTTPError as e:
            print(f"   ❌ Path Error: {e}")
            print(f"      This likely means coordinates are out of bounds")

        # Try a smaller coordinate
        print(f"\n6. Testing path to (10, 10)...")
        try:
            path_resp = get(f"/api/slam/path?X=10&Y=10")
            print(f"   Path Result: {path_resp}")
        except requests.exceptions.HTTPError as e:
            print(f"   ❌ Path Error: {e}")

        # Stop tracking
        print("\n7. Stopping tracking...")
        resp = post("/api/slam/track/stop")
        print(f"   Result: {resp}")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "="*70)
    print("DIAGNOSTIC COMPLETE")
    print("="*70)
    print("\nNext Steps:")
    print("- Check if your coordinates (359, 429) are within the map bounds")
    print("- Map coordinates should typically be < 200 for most indoor spaces")
    print("- Use the map width/height values to determine valid coordinates")


if __name__ == "__main__":
    main()