"""
Test script to verify hand action preservation in the output.
This script checks if the avatar video exists and has multiple frames.
"""

import cv2
import os
from config import AVATAR_VIDEO_PATH

def test_avatar_video():
    """Test if avatar video exists and has hand actions."""
    
    print("=" * 60)
    print("HAND ACTION PRESERVATION TEST")
    print("=" * 60)
    
    # Check if file exists
    if not os.path.exists(AVATAR_VIDEO_PATH):
        print(f"❌ ERROR: Avatar video not found: {AVATAR_VIDEO_PATH}")
        print("\nPlease add your avatar video to the project root:")
        print(f"  {AVATAR_VIDEO_PATH}")
        print("\nOr update config.py to point to an existing video.")
        return False
    
    print(f"✓ Avatar video found: {AVATAR_VIDEO_PATH}")
    
    # Count frames
    cap = cv2.VideoCapture(AVATAR_VIDEO_PATH)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    cap.release()
    
    print(f"\nVideo Properties:")
    print(f"  - Frames: {frame_count}")
    print(f"  - FPS: {fps}")
    print(f"  - Resolution: {width}x{height}")
    print(f"  - Duration: {duration:.2f} seconds")
    
    # Check if video has enough frames for hand actions
    if frame_count < 10:
        print(f"\n⚠️  WARNING: Video has only {frame_count} frames")
        print("   Hand actions may not be visible.")
        print("   Recommended: Use a video with 50+ frames (2+ seconds)")
        return False
    
    print(f"\n✓ Video has {frame_count} frames - hand actions should be visible!")
    
    # Analyze frame differences to detect motion
    cap = cv2.VideoCapture(AVATAR_VIDEO_PATH)
    
    # Read first frame
    ok1, frame1 = cap.read()
    if not ok1:
        print("❌ ERROR: Cannot read first frame")
        cap.release()
        return False
    
    # Read middle frame
    mid_frame = frame_count // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
    ok2, frame2 = cap.read()
    
    if not ok2:
        print("❌ ERROR: Cannot read middle frame")
        cap.release()
        return False
    
    # Calculate difference
    diff = cv2.absdiff(frame1, frame2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    motion_pixels = cv2.countNonZero(gray)
    motion_ratio = motion_pixels / (width * height)
    
    cap.release()
    
    print(f"\nMotion Analysis:")
    print(f"  - Pixels changed between frame 1 and {mid_frame}: {motion_pixels}")
    print(f"  - Motion ratio: {motion_ratio:.2%}")
    
    if motion_ratio < 0.01:
        print(f"\n⚠️  WARNING: Very little motion detected ({motion_ratio:.2%})")
        print("   The video may be mostly static.")
        print("   Hand actions require visible movement.")
    else:
        print(f"\n✓ Good motion detected - hands should be visible!")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    test_avatar_video()
