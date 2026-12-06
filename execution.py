import sys
import time
import random
import pyautogui
import pyperclip

if sys.platform == 'win32': 
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception as e:
        print(f"Warning: Could not set DPI awareness. Clicks may misalign on scaled displays. {e}")

class ExecutionEngine:
    def __init__(self):
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.2 

    def _denormalize_coords(self, model_coords, scale_factor):
        x_grid, y_grid = model_coords
        
        x_phys = int(x_grid / scale_factor)
        y_phys = int(y_grid / scale_factor)
        
        screen_width, screen_height = pyautogui.size()
        x_phys = max(2, min(x_phys, screen_width - 3))
        y_phys = max(2, min(y_phys, screen_height - 3))
        
        return x_phys, y_phys

    def _humanized_typing(self, text):
        has_special_chars = any(ord(char) > 127 or char in "\n\t{}\"'$\\" for char in text)

        if has_special_chars or len(text) > 60:
            pyperclip.copy(text)
            time.sleep(0.2)
            pyautogui.hotkey('ctrl', 'v')
            time.sleep(0.2)
        else:
            for char in text:
                pyautogui.write(char)
                time.sleep(random.uniform(0.04, 0.08))

    def execute_step(self, action_dict, scale_factor):
        action = action_dict.get("action")
        model_coords = action_dict.get("coordinate", [0, 0])
        input_text = action_dict.get("input_text")

        print(f"\n[Execution] Thought: {action_dict.get('thought')}")

        if action == "terminate":
            print("[Execution] Task complete. Halting loop.")
            return False

        x, y = None, None
        if model_coords and model_coords != [0, 0]:
            x, y = self._denormalize_coords(model_coords, scale_factor)
            pyautogui.moveTo(x, y, duration=0.1, tween=pyautogui.easeOutQuad)

        if action == "click":
            pyautogui.click()
            print(f"[Execution] Left-clicked at physical coords ({x}, {y})")
            
        elif action == "double_click":
            pyautogui.doubleClick()
            print(f"[Execution] Double-clicked at physical coords ({x}, {y})")
            
        elif action == "right_click":
            pyautogui.rightClick()
            print(f"[Execution] Right-clicked at physical coords ({x}, {y})")
            
        elif action == "type":
            if x is not None and y is not None:
                pyautogui.click(x, y)
                time.sleep(0.2)

            if input_text:
                self._humanized_typing(input_text)
                pyautogui.press('enter')
                print(f"[Execution] Typed '{input_text}' and pressed Enter.")
            else:
                print("[Execution] Warning: 'type' action called without input_text.")

        elif action == "press_key":
            if input_text:
                pyautogui.press(input_text)
                print(f"[Execution] Pressed key: {input_text}")
            else:
                print("[Execution] Warning: 'press_key' action called without input_text.")
                
        else:
            print(f"[Execution] Unrecognized action type: {action}")

        return True

if __name__ == "__main__":
    engine = ExecutionEngine()
    print("Execution module loaded.")