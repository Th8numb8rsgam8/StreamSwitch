import os
import glob
import subprocess

def is_video_index_available(device_index: int) -> bool:
    """
    Checks if a video device index exists and is a valid V4L2 capture device.
    """
    dev_path = f"/dev/video{device_index}"
    
    # 1. Check if the device node exists in /dev
    if not os.path.exists(dev_path):
        return False

    # 2. Use v4l2-ctl (v4l-utils) to verify it is a Video Capture device
    # (Prevents opening ISP/decoder nodes that report as /dev/videoX)
    try:
        cmd = ["v4l2-ctl", "-d", dev_path, "--all"]
        result = subprocess.run(
            cmd, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE, 
            text=True)
        
        # Must contain Video Capture capability
        if "Video Capture" in result.stdout:
            print(f"Device {device_index} is a video capture device")
            return True
        return False
    except FileNotFoundError:
        # Fallback if v4l2-ctl is not installed: Check basic read/write access
        return os.access(dev_path, os.R_OK | os.W_OK)

if __name__ == "__main__":

    for i in range(10):
        is_video_index_available(i)
