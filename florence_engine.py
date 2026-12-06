import time
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor
import transformers.dynamic_module_utils as dynamic_module_utils

# --- BULLETPROOF FIX FOR WINDOWS ---
_original_get_imports = dynamic_module_utils.get_imports
def _patched_get_imports(filename):
    imports = _original_get_imports(filename)
    if "flash_attn" in imports:
        imports.remove("flash_attn")
    return imports
dynamic_module_utils.get_imports = _patched_get_imports
# ------------------------------------

class FlorenceEngine:
    def __init__(self, model_id="microsoft/Florence-2-base"):
        print("Loading Microsoft Florence-2-base (0.7B parameters)...")
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
            trust_remote_code=True,
            attn_implementation="sdpa"
        ).to(self.device)

        self.processor = AutoProcessor.from_pretrained(
            model_id, 
            trust_remote_code=True
        )

    def locate_ui_element(self, rgb_image, target_element_name):
        if isinstance(rgb_image, np.ndarray):
            pil_image = Image.fromarray(rgb_image).convert("RGB")
        else:
            pil_image = rgb_image.convert("RGB")

        # ---------------------------------------------------------
        # STRATEGY 1: OCR Text Search (Best for GUIs and Buttons)
        # ---------------------------------------------------------
        ocr_prompt = "<OCR_WITH_REGION>"
        inputs = self.processor(text=ocr_prompt, images=pil_image, return_tensors="pt")
        inputs["pixel_values"] = inputs["pixel_values"].to(self.device, self.torch_dtype)
        inputs["input_ids"] = inputs["input_ids"].to(self.device)

        print(f"Scanning screen text for: '{target_element_name}'...")
        
        generated_ids = self.model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=2048, 
            num_beams=1,
            early_stopping=False,
        )
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed_answer = self.processor.post_process_generation(
            generated_text, task=ocr_prompt, image_size=(pil_image.width, pil_image.height)
        )
        
        ocr_results = parsed_answer.get(ocr_prompt, {})
        if ocr_results and "labels" in ocr_results:
            labels = ocr_results["labels"]
            quad_boxes = ocr_results["quad_boxes"]
            
            search_term = target_element_name.lower().replace("the number ", "").replace("the ", "").replace(" button", "").strip()
            
            # PASS 1: Exact Match
            for i, label in enumerate(labels):
                clean_label = label.lower().strip()
                if search_term == clean_label:
                    print(f"✅ OCR Exact Match Found: '{label}'")
                    box = quad_boxes[i]
                    center_x = int(sum(box[0::2]) / 4)
                    center_y = int(sum(box[1::2]) / 4)
                    return [center_x, center_y]
                    
            # PASS 2: Partial Match Fallback
            if len(search_term) > 1:
                for i, label in enumerate(labels):
                    clean_label = label.lower().strip()
                    if search_term in clean_label:
                        print(f"✅ OCR Partial Match Found: '{label}'")
                        box = quad_boxes[i]
                        center_x = int(sum(box[0::2]) / 4)
                        center_y = int(sum(box[1::2]) / 4)
                        return [center_x, center_y]

        # ---------------------------------------------------------
        # STRATEGY 2: Visual Grounding (Fallback for Icons/Images)
        # ---------------------------------------------------------
        print(f"OCR didn't find '{target_element_name}'. Falling back to visual shape grounding...")
        grounding_prompt = f"<CAPTION_TO_PHRASE_GROUNDING> {target_element_name}"
        inputs = self.processor(text=grounding_prompt, images=pil_image, return_tensors="pt")
        inputs["pixel_values"] = inputs["pixel_values"].to(self.device, self.torch_dtype)
        inputs["input_ids"] = inputs["input_ids"].to(self.device)

        generated_ids = self.model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=1,
            early_stopping=False,
        )
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed_answer = self.processor.post_process_generation(
            generated_text, task="<CAPTION_TO_PHRASE_GROUNDING>", image_size=(pil_image.width, pil_image.height)
        )

        results = parsed_answer.get("<CAPTION_TO_PHRASE_GROUNDING>", {})
        if not results or len(results.get("bboxes", [])) == 0:
            print("❌ Element not found on screen.")
            return None

        best_bbox = None
        min_area = float('inf')
        
        for bbox in results["bboxes"]:
            box_width = bbox[2] - bbox[0]
            box_height = bbox[3] - bbox[1]
            area = box_width * box_height
            
            if box_width < (pil_image.width * 0.8) and box_height < (pil_image.height * 0.8):
                if area < min_area:
                    min_area = area
                    best_bbox = bbox

        if best_bbox is None:
            print(f"❌ Vision Failsafe: Only found giant bounding boxes. Hallucination blocked.")
            return None

        center_x = int((best_bbox[0] + best_bbox[2]) / 2)
        center_y = int((best_bbox[1] + best_bbox[3]) / 2)
        return [center_x, center_y]

    def read_value(self, rgb_image, question):
        if isinstance(rgb_image, np.ndarray):
            pil_image = Image.fromarray(rgb_image).convert("RGB")
        else:
            pil_image = rgb_image.convert("RGB")

        task_prompt = "<VQA>"
        prompt = f"{task_prompt} {question}"

        inputs = self.processor(text=prompt, images=pil_image, return_tensors="pt")
        inputs["pixel_values"] = inputs["pixel_values"].to(self.device, self.torch_dtype)
        inputs["input_ids"] = inputs["input_ids"].to(self.device)

        print(f"👀 Asking Florence-2: '{question}'...")

        generated_ids = self.model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=1,
            early_stopping=False,
        )

        generated_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=False
        )[0]

        parsed_answer = self.processor.post_process_generation(
            generated_text,
            task=task_prompt,
            image_size=(pil_image.width, pil_image.height),
        )

        extracted_text = parsed_answer.get(task_prompt, "")
        if isinstance(extracted_text, list):
            extracted_text = " ".join(extracted_text)

        extracted_text = str(extracted_text).strip()
        
        # --- Clean hallucinated internal tags if the VLM panics ---
        if extracted_text.startswith("QA>"):
            extracted_text = extracted_text.replace("QA>", "").strip()
        if "<poly>" in extracted_text:
            extracted_text = extracted_text.split("<poly>")[0].strip()
            
        print(f"📄 Read Value: '{extracted_text}'")
        return extracted_text

if __name__ == "__main__":
    florence = FlorenceEngine()
    print("FlorenceEngine loaded successfully with VQA and OCR support!")