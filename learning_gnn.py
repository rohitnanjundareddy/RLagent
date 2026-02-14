from mistyPy import Robot
import requests
import time

# Test connection first
MISTY_IP = "192.168.0.194"

print(f"Testing connection to Misty at {MISTY_IP}...")
try:
    response = requests.get(f"http://{MISTY_IP}/api/device", timeout=5)
    if response.status_code == 200:
        print("✓ Connection successful!")
    else:
        print(f"✗ Connection failed: Status {response.status_code}")
        exit(1)
except Exception as e:
    print(f"✗ Cannot reach Misty at {MISTY_IP}")
    print(f"Error: {e}")
    print("\nPlease check:")
    print("1. Misty is powered on")
    print("2. IP address is correct")
    print("3. You're on the same network as Misty")
    exit(1)

# Connect to Misty
print("Connecting to Misty...")
misty = Robot(MISTY_IP)
print("✓ Connected!")