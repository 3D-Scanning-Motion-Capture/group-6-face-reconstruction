import cv2
import os
import time
import argparse
import numpy as np

# Argument parser to read folder path from command line
parser = argparse.ArgumentParser(description="Play a sequence of image frames as a video.")
parser.add_argument("folder", help="Path to the folder containing image frames")
parser.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30)")
args = parser.parse_args()

frames_dir = args.folder
fps = args.fps
delay = 1.0 / fps

# Validate folder
if not os.path.isdir(frames_dir):
    print(f"Error: {frames_dir} is not a valid directory.")
    exit(1)

# List and sort image files
frame_files = sorted([
    os.path.join(frames_dir, f)
    for f in os.listdir(frames_dir)
    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
])

frames = frame_files.copy()

if not frame_files:
    print("No image frames found in the specified directory.")
    exit()

first_frame = cv2.imread(frame_files.pop(), cv2.IMREAD_GRAYSCALE)
print(first_frame.shape)
print(first_frame.dtype)
print(first_frame.m)

# Display frames as video
running = True
while running:
    
    
    for frame_file in frame_files:
        frame = cv2.imread(frame_file, cv2.IMREAD_GRAYSCALE)
        if frame is None:
            print(f"Warning: Could not read {frame_file}")
            continue
        
        
        # hsv = cv2.cvtColor(frame, cv2.)

        # h, s, v = cv2.split(hsv)
        # h_new = np.mod(h + hue_offset, 180).astype(np.uint8)
        # hsv = cv2.merge([h_new, s, v])
        # bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        hue = cv2.normalize(frame, None, 0, 179, cv2.NORM_MINMAX)
        
        hsv = np.zeros((frame.shape[0], frame.shape[1], 3), np.uint8)
        hsv[..., 0] = hue
        hsv[..., 1] = 255
        hsv[..., 2] = 255
        
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        cv2.imshow('Video Playback', frame)
        if cv2.waitKey(int(delay * 1000)) & 0xFF == ord('q'):
            running = False
            break
        
cv2.destroyAllWindows()
