import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Stub out heavy/external dependencies before importing main.py
MOCK_MODULES = [
    "cv2",
    "mss",
    "numpy",
    "PIL",
    "PIL.Image",
    "torch",
    "transformers",
    "pyautogui",
    "openai",
    "requests",
    "perception",
    "florence_engine",
    "execution",
    "memory",
]
for mod_name in MOCK_MODULES:
    sys.modules.setdefault(mod_name, MagicMock())

from main import AutonomousOrchestrator, MicroAgent


class TestMicroAgentCore(unittest.TestCase):
    def setUp(self):
        self.mock_vision = MagicMock()
        self.mock_vision.run_task.return_value = True
        self.orchestrator = AutonomousOrchestrator(self.mock_vision)

    def test_microagent_initializes(self):
        agent = MicroAgent()
        self.assertIsNotNone(agent)

    def test_orchestrator_initializes(self):
        self.assertIsNotNone(self.orchestrator)

    @patch("main.time.sleep")
    @patch("main.pyautogui")
    def test_launch_app_via_keyboard(self, mock_pyautogui, mock_sleep):
        self.orchestrator._launch_app_via_keyboard("notepad")

        # Verify the app name was typed and Enter was pressed
        self.assertTrue(mock_pyautogui.write.called)
        typed_text = mock_pyautogui.write.call_args[0][0]
        self.assertEqual(typed_text, "notepad")

        pressed_keys = [call[0][0] for call in mock_pyautogui.press.call_args_list]
        self.assertIn("enter", pressed_keys)


if __name__ == "__main__":
    unittest.main()