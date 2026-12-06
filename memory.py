import sqlite3
import json
import cv2
import numpy as np

class VisualMemory:
    def __init__(self, db_path="agent_memory.db"):
        """
        Initializes the SQLite database for state logging and macro replay.
        """
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self._init_db()

    def _init_db(self):
        """Creates the memory table if it doesn't exist."""
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS execution_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT,
                step_index INTEGER,
                screen_hash TEXT,
                action_json TEXT,
                scale_factor REAL,
                latency_ms REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        self.conn.commit()

    def _compute_ahash(self, image):
        """
        Computes an Average Hash (aHash) of the screen.
        This provides a robust visual fingerprint that ignores minor noise.
        """
        # 1. Resize to a tiny 8x8 grid (64 pixels total)
        resized = cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA)
        
        # 2. Convert to grayscale if it isn't already
        if len(resized.shape) == 3:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        else:
            gray = resized
            
        # 3. Calculate the mean pixel value
        mean_val = np.mean(gray)
        
        # 4. Create a binary string: 1 if pixel > mean, 0 otherwise
        hash_bits = "".join(['1' if pixel > mean_val else '0' for pixel in gray.flatten()])
        
        # Convert the 64-bit string to a hex representation for compact storage
        return hex(int(hash_bits, 2))[2:].zfill(16)

    def get_cached_action(self, task_id, step_index, current_image):
        """
        Checks if the agent has successfully executed this exact step before.
        """
        current_hash = self._compute_ahash(current_image)
        
        self.cursor.execute('''
            SELECT action_json, scale_factor FROM execution_log
            WHERE task_id = ? AND step_index = ? AND screen_hash = ?
            ORDER BY timestamp DESC LIMIT 1
        ''', (task_id, step_index, current_hash))
        
        row = self.cursor.fetchone()
        if row:
            print(f"[Memory] Visual Match Found! Bypassing VLM (Hash: {current_hash})")
            return json.loads(row[0]), row[1]
            
        return None, None

    def log_step(self, task_id, step_index, current_image, action_dict, scale_factor, latency_ms):
        """
        Records the successful execution of a step.
        """
        screen_hash = self._compute_ahash(current_image)
        action_str = json.dumps(action_dict)
        
        self.cursor.execute('''
            INSERT INTO execution_log (task_id, step_index, screen_hash, action_json, scale_factor, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (task_id, step_index, screen_hash, action_str, scale_factor, latency_ms))
        
        self.conn.commit()
        print(f"[Memory] Logged step {step_index} for task '{task_id}'.")

# --- Test the Memory Engine ---
if __name__ == "__main__":
    memory = VisualMemory(":memory:") # Use in-memory DB for testing
    
    # Create two slightly different dummy images
    img1 = np.full((1000, 1000, 3), 200, dtype=np.uint8)
    img2 = np.full((1000, 1000, 3), 200, dtype=np.uint8)
    # Add a tiny visual artifact to img2 (simulating a blinking cursor)
    cv2.rectangle(img2, (10, 10), (12, 12), (0, 0, 0), -1)
    
    mock_action = {"action": "click", "coordinate": [500, 500]}
    
    print("Logging img1...")
    memory.log_step("export_invoices", 1, img1, mock_action, 0.5, 1200)
    
    print("\nChecking for cached action using img1...")
    action, scale = memory.get_cached_action("export_invoices", 1, img1)
    print(f"Retrieved: {action}")
    
    print("\nChecking for cached action using img2 (simulated UI noise)...")
    action2, scale2 = memory.get_cached_action("export_invoices", 1, img2)
    # The aHash should ignore the tiny 2x2 pixel difference and return the cached action
    print(f"Retrieved despite noise: {action2}")