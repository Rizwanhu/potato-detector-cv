import json
import os
import time
import cv2
import numpy as np
from src.detector import PotatoDetector
from src.tracker import PotatoTracker


def load_config(config_path: str = 'config/settings.json') -> dict:
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        return json.load(f)


def ensure_output_dir(output_file: str):
    """Ensure output directory exists."""
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)


def write_count(count: int, output_file: str):
    """Write count to output file."""
    ensure_output_dir(output_file)
    with open(output_file, 'w') as f:
        f.write(f"Total Potatoes Detected: {count}\n")
        f.write(f"Last Updated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def draw_debug_info(frame: np.ndarray, potatoes: list, count: int, fps: float) -> np.ndarray:
    """Draw debug information on frame."""
    # Draw detected potatoes
    for potato in potatoes:
        x, y, w, h = potato['x'], potato['y'], potato['w'], potato['h']
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(frame, potato['center'], 5, (0, 0, 255), -1)

    # Draw count and FPS
    cv2.putText(frame, f"Count: {count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    return frame


def main():
    """Main entry point."""
    config = load_config('config/settings.json')

    # Extract config
    detector_config = config['detection']
    camera_config = config['camera']
    output_config = config['output']

    # Initialize detector and tracker
    detector = PotatoDetector(detector_config)
    tracker = PotatoTracker(max_distance=detector_config['tracking_distance'])

    # Video source
    video_source = camera_config['video_source']
    frame_skip = camera_config['frame_skip']
    show_debug = camera_config.get('show_debug', True)
    output_file = output_config['count_file']

    # Open video capture
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error: Cannot open video source {video_source}")
        return

    # Create output directory
    ensure_output_dir(output_file)

    print(f"Starting potato detection...")
    print(f"Press 'q' to quit")

    frame_count = 0
    last_time = time.time()
    fps = 0
    total_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Skip frames for speed
            if frame_count % frame_skip != 0:
                continue

            # Run detection
            potatoes, fg_mask = detector.detect(frame)

            # Update tracker
            tracker.update(potatoes)

            # Get newly counted potatoes
            new_count = tracker.get_newly_counted()
            total_count += new_count

            # Write count to file
            write_count(total_count, output_file)

            # Calculate FPS
            current_time = time.time()
            if current_time - last_time >= 1.0:
                fps = frame_count / (current_time - last_time)
                frame_count = 0
                last_time = current_time

            # Show debug window
            if show_debug:
                # Combine frame and mask for display
                debug_frame = draw_debug_info(frame.copy(), potatoes, total_count, fps)
                fg_mask_display = cv2.resize(fg_mask, (640, 480))

                # Stack horizontally
                combined = np.hstack([debug_frame, cv2.cvtColor(fg_mask_display, cv2.COLOR_GRAY2BGR)])
                cv2.imshow('Potato Detection', combined)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        cap.release()
        if show_debug:
            cv2.destroyAllWindows()

        print(f"Final count: {total_count}")
        print(f"Count saved to: {output_file}")


if __name__ == '__main__':
    main()