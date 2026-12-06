# MicroAgent
[![Run MicroAgent Unit Tests](https://github.com/BaseAnkit/MicroAgent/actions/workflows/tests.yml/badge.svg)](https://github.com/BaseAnkit/MicroAgent/actions/workflows/tests.yml)

**A local-first, hybrid multimodal GUI automation agent for desktop workflows.**

MicroAgent translates natural language commands into native OS keyboard and mouse actions without relying on cloud APIs, paid vision endpoints, or brittle HTML DOM selectors. It combines deterministic OS-level shortcuts with local visual grounding (**Microsoft Florence-2**) and SQLite-backed macro caching.

---

## Key Features

*   **100% Local & Privacy-First:** Runs entirely on-device—no screenshots or sensitive desktop data ever leave your machine.
*   **Hybrid Smart Controller:** Routes OS-level intents (launching apps, global searches) to instant keyboard shortcuts and reserves visual grounding for in-app UI interactions.
*   **High-Speed Screen Ingestion:** Uses `mss` for sub-15ms screen capture, downscaled to a `768px` grid for fast local inference.
*   **DPI-Aware Execution Layer:** Translates normalized model bounding boxes into physical monitor coordinates with Windows DPI awareness (`SetProcessDpiAwareness`) and edge clamping to prevent PyAutoGUI failsafe crashes.
*   **Visual Macro Memory (SQLite):** Logs every successful step and screen state hash to bypass vision inference on repetitive workflows.

---

## System Architecture

MicroAgent is split into five modular subsystems:

1.  **`main.py` (Hybrid Smart Controller):** Parses user prompts, dispatches OS keyboard shortcuts for app launching/searching, and routes UI-specific tasks to the vision pipeline.
2.  **`perception.py` (Screen Ingestion):** Captures raw monitor frames via `mss`, converts them to RGB NumPy arrays, and resizes them to `768px` while tracking the scale factor.
3.  **`florence_engine.py` (Local Vision Grounding):** Runs `microsoft/Florence-2-base` using `<OD>` (Object Detection) prompts to return exact bounding boxes for target UI elements.
4.  **`execution.py` (OS Hardware Dispatch):** De-normalizes bounding box centers to physical screen pixels, clamps coordinates away from screen corners, and dispatches humanized mouse/keyboard events via `PyAutoGUI`.
5.  **`memory.py` (Persistence & Replay):** Stores task IDs, visual hashes, coordinates, and inference latency in `agent_memory.db` for deterministic macro replays.

---

## Engineering Trade-offs

*   **Florence-2 vs. Qwen2-VL-2B:** Early prototypes used quantized Qwen2-VL-2B via `llama.cpp`, which averaged ~60s per frame on CPU and occasionally hallucinated coordinates on dynamic taskbars. Switching to **Florence-2-base** (0.7B) dropped latency to ~3s and improved bounding-box grounding accuracy.
*   **Hybrid Routing vs. Pure Vision:** Pure vision agents waste compute trying to locate shifting desktop/taskbar icons. Offloading app launches to native OS keyboard shortcuts makes multi-app workflows faster and more reliable.

---

## Tech Stack

*   **Language:** Python 3.10+
*   **Vision Model:** Microsoft Florence-2-base (`transformers`, `torch`, `accelerate`)
*   **Screen Capture & Processing:** `mss`, `opencv-python`, `Pillow`, `numpy`
*   **OS Automation:** `PyAutoGUI`, `ctypes` (Windows DPI scaling)
*   **Memory:** `sqlite3`

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/MicroAgent.git
   cd MicroAgent
