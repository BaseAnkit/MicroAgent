import time
import cv2
import numpy as np
import mss

class ScreenIngestionEngine:
    # CHANGE target_size from 1000 to 768
    def __init__(self, target_size=768, change_threshold_percent=0.5):
        """
        Initializes the ingestion engine.
        :param target_size: Maximum width/height for the VLM virtual canvas.
        :param change_threshold_percent: Minimum pixel change percentage to trigger a new state.
        """
        self.target_size = target_size
        self.change_threshold = change_threshold_percent
        self.sct = mss.mss()
        self.monitor = self.sct.monitors[1]  # Index 1 is the primary monitor
        self.prev_gray_frame = None

    def capture_frame(self):
        """Captures the screen and strips the alpha channel for processing speed."""
        # Grab the raw pixels from the primary monitor
        raw_capture = self.sct.grab(self.monitor)
        
        # Convert to numpy array and drop the Alpha channel (BGRA -> BGR)
        # This reduces memory overhead by 25% immediately
        frame = np.array(raw_capture)[:, :, :3]
        return frame

    def resize_for_vlm(self, frame):
        """Resizes the frame to fit the 1000x1000 grid while maintaining aspect ratio."""
        h, w = frame.shape[:2]
        
        # Calculate scaling factor to fit within target_size x target_size
        scale = min(self.target_size / w, self.target_size / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # INTER_AREA is the most accurate interpolation method for downscaling
        resized_frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized_frame, scale

    def has_state_changed(self, current_gray_frame):
        """Compares the current frame to the previous frame to detect UI updates."""
        if self.prev_gray_frame is None:
            self.prev_gray_frame = current_gray_frame
            return True

        # Compute absolute difference between current and previous frame
        diff = cv2.absdiff(self.prev_gray_frame, current_gray_frame)
        
        # Apply a binary threshold to filter out microscopic rendering noise (e.g., video compression)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        
        # Calculate the percentage of pixels that changed
        changed_pixels = np.count_nonzero(thresh)
        total_pixels = thresh.size
        change_percentage = (changed_pixels / total_pixels) * 100

        # Update previous frame if a significant change occurred
        if change_percentage >= self.change_threshold:
            self.prev_gray_frame = current_gray_frame
            return True
            
        return False

    def get_observation(self):
        """
        Main pipeline method for the agent loop.
        Returns the processed RGB image (for the VLM), scale factor, and boolean state change.
        """
        start_time = time.perf_counter()

        # 1. Capture and resize
        raw_bgr = self.capture_frame()
        resized_bgr, scale_factor = self.resize_for_vlm(raw_bgr)

        # 2. Convert to Grayscale for fast diffing
        current_gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
        is_new_state = self.has_state_changed(current_gray)

        # 3. Convert BGR to RGB (Required format for Qwen2-VL/Moondream)
        final_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

        latency = (time.perf_counter() - start_time) * 1000

        return {
            "image": final_rgb,
            "scale_factor": scale_factor,
            "is_new_state": is_new_state,
            "latency_ms": round(latency, 2)
        }

# --- Test the ingestion loop ---
if __name__ == "__main__":
    engine = ScreenIngestionEngine()
    print("Starting screen ingestion loop. Press Ctrl+C to stop.")
    
    try:
        while True:
            obs = engine.get_observation()
            if obs["is_new_state"]:
                print(f"UI Change Detected! | Latency: {obs['latency_ms']}ms | VLM Frame Shape: {obs['image'].shape}")
            time.sleep(0.1) # Simulate 10 FPS agent tick rate
    except KeyboardInterrupt:
        print("Stopping engine.")