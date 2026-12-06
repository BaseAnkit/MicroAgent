import sys
if sys.platform == 'win32':
    import ctypes
    try:
        # Force Python to see the TRUE physical resolution
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass

import time
import json
import pyautogui
from openai import OpenAI

# Local MicroAgent Modules
from perception import ScreenIngestionEngine
from florence_engine import FlorenceEngine
from execution import ExecutionEngine
from memory import VisualMemory

class MicroAgent:
    def __init__(self):
        print("Initializing Florence-2 MicroAgent Subsystems...")
        self.perception = ScreenIngestionEngine(target_size=768)
        self.vision = FlorenceEngine()
        self.execution = ExecutionEngine()
        self.memory = VisualMemory()
        
    def run_task(self, task_id, target_element, input_text=None):
        print(f"\n--- Starting Vision Task: {task_id} ---")
        
        obs = self.perception.get_observation()
        image = obs["image"]
        scale = obs["scale_factor"]
        
        action_dict, cached_scale = self.memory.get_cached_action(task_id, 1, image)
        
        if not action_dict:
            start_infer = time.perf_counter()
            coords = self.vision.locate_ui_element(image, target_element)
            latency = (time.perf_counter() - start_infer) * 1000
            
            if coords:
                print(f"VLM Latency: {latency:.2f}ms")
                action_type = "type" if input_text else "click"
                
                action_dict = {
                    "thought": f"Florence-2 located '{target_element}'.",
                    "action": action_type,
                    "coordinate": coords,
                    "input_text": input_text
                }
                self.memory.log_step(task_id, 1, image, action_dict, scale, latency)
            else:
                print(f"\n❌ Vision Failure: Could not find '{target_element}' on screen.")
                return False
        
        self.execution.execute_step(action_dict, cached_scale or scale)
        if input_text:
            print(f"\n✅ Successfully typed '{input_text}' into '{target_element}'.")
        else:
            print(f"\n✅ Successfully clicked '{target_element}'.")
        return True


class AutonomousOrchestrator:
    def __init__(self, vision_agent):
        self.vision = vision_agent
        pyautogui.PAUSE = 0.5
        self.memory_variables = {}
        
        print("🔌 Connecting to Local LM Studio Server (Port 1234)...")
        self.client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")
        
        self.router_schema = {
            "type": "json_object",
            "schema": {
                "type": "object",
                "properties": {
                    "thought": {"type": "string"},
                    "intent": {"type": "string", "enum": ["launch_app", "vision_interaction", "read_screen", "terminate"]},
                    "app_name": {"type": ["string", "null"]},
                    "target_element": {
                        "type": ["string", "null"],
                        "description": "CRITICAL: Must be the EXACT text written on the button, with NO extra words. To click the 7 button, output '7'. To click the plus button, output '+'. For icons without text, use a 1-word description."
                    },
                    "input_text": {"type": ["string", "null"]},
                    "question": {
                        "type": ["string", "null"],
                        "description": "CRITICAL: The exact question to ask the screen, e.g., 'What is the Client ID?'. NEVER leave this blank or output 'None'."
                    },
                    "variable_name": {"type": ["string", "null"]}
                },
                "required": ["thought", "intent", "app_name", "target_element", "input_text", "question", "variable_name"]
            }
        }

    def run_autonomous_loop(self, goal, max_steps=10):
        print(f"\n🚀 [Orchestrator] Initializing Autonomous Loop for Goal: '{goal}'")
        action_history = []
        self.memory_variables.clear()
        
        for step in range(1, max_steps + 1):
            print(f"\n" + "-"*40)
            print(f"🔄 Step {step}/{max_steps} | Thinking...")
            
            schema_string = json.dumps(self.router_schema["schema"], indent=2)
            
            system_prompt = (
                "You are an autonomous GUI agent orchestrator. "
                "You have access to a memory dictionary. "
                "Determine the single NEXT logical step. "
                "CRITICAL RULE FOR VISION: When using 'vision_interaction', the 'target_element' MUST be the exact text on the screen (e.g., '7', '+'). Do not add conversational filler. "
                "CRITICAL RULE FOR TYPING: If you need to type text, do NOT set the 'target_element' to the text you want to type. Set 'target_element' to a description of the input box (e.g., 'the blank text editor', 'Search bar'), and place the text to type inside the 'input_text' field! "
                "CRITICAL RULE FOR TERMINATION: Evaluate the PAST ACTIONS. If the overarching GOAL has been fully achieved, "
                "you MUST output the 'terminate' intent immediately. "
                "You MUST output ONLY valid JSON matching this exact schema with no markdown formatting:\n"
                f"{schema_string}"
            )
            
            # Slice the history to prevent memory overflow crashes
            recent_actions = action_history[-4:] if action_history else 'None'
            
            user_state = (
                f"GOAL: {goal}\n"
                f"RECENT ACTIONS: {json.dumps(recent_actions)}\n"
                f"MEMORY VARIABLES: {json.dumps(self.memory_variables)}\n\n"
                "What is the exact next step? Return raw JSON only."
            )
            
            response = self.client.chat.completions.create(
                model="local-model",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_state}
                ],
                temperature=0.0
            )
            
            raw_reply = response.choices[0].message.content.strip()
            
            if raw_reply.startswith("```json"):
                raw_reply = raw_reply[7:-3].strip()
            elif raw_reply.startswith("```"):
                raw_reply = raw_reply[3:-3].strip()
                
            try:
                command = json.loads(raw_reply)
            except json.JSONDecodeError:
                print(f"❌ LLM failed to output valid JSON. Raw output: {raw_reply}")
                break
                
            intent = command.get("intent")
            print(f"🧠 Thought: {command.get('thought')}")
            
            def format_input_text(text):
                if not text: return None
                for key, val in self.memory_variables.items():
                    text = text.replace(f"{{{key}}}", str(val))
                return text

            if intent == "terminate":
                print(f"✅ [Orchestrator] Goal reached! Shutting down loop.")
                break
                
            elif intent == "launch_app":
                print(f"🎯 Action: Launch '{command['app_name']}'")
                self._launch_app_via_keyboard(command["app_name"])
                
                typed_text = format_input_text(command.get("input_text"))
                if typed_text:
                    print(f"⌨️ Typing: '{typed_text}'")
                    pyautogui.write(typed_text, interval=0.05)
                    pyautogui.press('enter')
                    action_history.append(f"Launched {command['app_name']} and typed '{typed_text}'")
                else:
                    action_history.append(f"Launched application {command['app_name']}")
                
            elif intent == "vision_interaction":
                print(f"🎯 Action: Vision -> Click '{command['target_element']}'")
                task_id = f"task_{step}_{int(time.time())}"
                time.sleep(2)
                
                typed_text = format_input_text(command.get("input_text"))
                
                try:
                    success = self.vision.run_task(task_id, command["target_element"], typed_text)
                    if success:
                        if typed_text:
                            action_history.append(f"Clicked '{command['target_element']}' and typed '{typed_text}'")
                        else:
                            action_history.append(f"Clicked '{command['target_element']}'")
                    else:
                        print("❌ Vision step failed.")
                        break
                except pyautogui.FailSafeException:
                    print("⚠️ Failsafe triggered! You bumped the mouse into the corner. Retrying step...")
                    time.sleep(2)
                    continue
                    
            elif intent == "read_screen":
                print(f"🎯 Action: Extract Value -> '{command['question']}'")
                time.sleep(2)
                
                obs = self.vision.perception.get_observation()
                extracted_val = self.vision.vision.read_value(obs["image"], command["question"])
                
                if extracted_val:
                    var_name = command["variable_name"]
                    self.memory_variables[var_name] = extracted_val
                    action_history.append(f"Read screen and saved {var_name}='{extracted_val}'")
                    print(f"💾 Saved to Memory: {var_name} = {extracted_val}")
                else:
                    print("❌ Failed to read value.")
                    break
            
            time.sleep(1.5)
        
    def _launch_app_via_keyboard(self, app_name):
        pyautogui.press('win')
        time.sleep(1)
        pyautogui.write(app_name, interval=0.05)
        time.sleep(1)
        pyautogui.press('enter')
        time.sleep(3)

if __name__ == "__main__":
    try:
        agent = MicroAgent()
        orchestrator = AutonomousOrchestrator(agent)
        print("\n✅ Autonomous Orchestrator is ready!")
        
        while True:
            goal = input("\n🤖 Enter a complex, multi-step goal:\n> ")
            if goal.lower() in ['exit', 'quit']: break
            if not goal.strip(): continue
                
            orchestrator.run_autonomous_loop(goal)
            
    except KeyboardInterrupt:
        print("\nAgent loop terminated.")