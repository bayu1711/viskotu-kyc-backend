import time
import numpy as np
import easyocr
import asyncio
from typing import Dict, Any
from config import settings
import logging

logger = logging.getLogger(__name__)

# Global single-instance reader
_READER = None

class OcrServiceError(Exception):
    """Raised when the OCR engine encounters an internal failure."""
    pass

def get_reader():
    global _READER
    if _READER is None:
        logger.info("Initializing EasyOCR reader (this happens once)...")
        # Initialize easyocr reader. English only, CPU mode on mac since MPS is not fully supported for all ops yet by easyocr without custom config.
        _READER = easyocr.Reader(['en'], gpu=False, verbose=False)
        logger.info("✓ EasyOCR reader ready.")
    return _READER

def is_engine_loaded() -> bool:
    global _READER
    return _READER is not None

async def run_ocr(img: np.ndarray) -> Dict[str, Any]:
    """
    Run EasyOCR on a numpy image array asynchronously.
    """
    start_time = time.time()
    logger.info("Processing document for OCR...")
    
    try:
        reader = get_reader()
        
        # Run inference in a threadpool so it doesn't block the async event loop
        loop = asyncio.get_running_loop()
        # reader.readtext(img) returns a list of tuples: (bbox, text, prob)
        res = await loop.run_in_executor(None, reader.readtext, img)
        
        text_blocks = []
        full_text_list = []
        confidences = []
        
        for (bbox, text, prob) in res:
            # We don't necessarily need the bbox coordinates for our simple API
            if prob > 0.5: # Filter out low confidence
                # Extract coordinates (EasyOCR returns 4 points: [[x1, y1], [x2, y2], [x3, y3], [x4, y4]])
                pts = [[int(pt[0]), int(pt[1])] for pt in bbox]
                
                text_blocks.append({
                    "text": text,
                    "confidence": float(prob),
                    "bounding_box": pts
                })
                full_text_list.append(text)
                confidences.append(float(prob))
        
        full_text = "\n".join(full_text_list)
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        
        elapsed = time.time() - start_time
        logger.info(f"OCR completed in {elapsed:.2f}s. Extracted {len(text_blocks)} blocks.")
        
        return {
            "text_blocks": text_blocks,
            "full_text": full_text,
            "average_confidence": avg_conf,
            "total_blocks": len(text_blocks)
        }
    
    except Exception as e:
        logger.error(f"OCR Error: {str(e)}")
        raise OcrServiceError(f"OCR failed: {str(e)}")
