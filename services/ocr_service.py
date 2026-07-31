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
        
        # --- Structured Data Extraction ---
        import re
        
        # 1. Name: naive extraction following "Name"
        name_match = re.search(r'(?i)(name|surname|given names?)[\s:]*([A-Z\s]+)', full_text)
        name = name_match.group(2).strip() if name_match else None
        
        # 2. DOB: DD/MM/YYYY or YYYY-MM-DD
        dob_match = re.search(r'\b(\d{2}[-/]\d{2}[-/]\d{4}|\d{4}[-/]\d{2}[-/]\d{2})\b', full_text)
        dob = dob_match.group(1) if dob_match else None
        
        # 3. Document Number: 8-12 alphanumeric
        # Filter out matches that are just dates or common words by ensuring it has letters and numbers if possible, 
        # or just grab the first long alphanumeric string that isn't a date.
        doc_match = re.search(r'\b([A-Z0-9]{8,12})\b', re.sub(r'\b(\d{2}[-/]\d{2}[-/]\d{4})\b', '', full_text))
        doc_number = doc_match.group(1) if doc_match else None
        
        # 4. Gender
        gender_match = re.search(r'\b(M|F|Male|Female|Sex[\s:]*[MF])\b', full_text, re.IGNORECASE)
        gender = gender_match.group(1).upper() if gender_match else None
        if gender and "SEX" in gender:
            gender = gender.split()[-1].strip(":")
            
        structured_data = {
            "name": name,
            "dob": dob,
            "document_number": doc_number,
            "gender": gender
        }
        
        # --- MRZ Extraction ---
        mrz_data_dict = None
        
        try:
            from mrz.checker.td1 import TD1CodeChecker
            from mrz.checker.td2 import TD2CodeChecker
            from mrz.checker.td3 import TD3CodeChecker
            from mrz.checker.mrva import MRVACodeChecker
            from mrz.checker.mrvb import MRVBCodeChecker
            
            # Find lines that are mostly MRZ characters
            # MRZ lines are typically 30-44 chars long, contain uppercase letters, numbers, and many '<'
            mrz_lines = []
            for line in full_text_list:
                cleaned = line.replace(" ", "").upper()
                if len(cleaned) >= 25 and cleaned.count('<') >= 2:
                    # Clean any non-MRZ characters (OCR noise like periods or commas)
                    cleaned = re.sub(r'[^A-Z0-9<]', '<', cleaned)
                    mrz_lines.append(cleaned)
                    
            if mrz_lines:
                # Keep the last 2 or 3 lines as MRZ
                if len(mrz_lines) > 3:
                    mrz_lines = mrz_lines[-3:]
                    
                # Pad to standard lengths and try checkers
                # TD1: 3 lines x 30
                # TD2/MRVB: 2 lines x 36
                # TD3/MRVA: 2 lines x 44
                
                checkers = []
                if len(mrz_lines) >= 3:
                    padded = "\n".join(l.ljust(30, '<')[:30] for l in mrz_lines[-3:])
                    checkers.append(TD1CodeChecker(padded))
                if len(mrz_lines) >= 2:
                    padded_36 = "\n".join(l.ljust(36, '<')[:36] for l in mrz_lines[-2:])
                    checkers.append(TD2CodeChecker(padded_36))
                    checkers.append(MRVBCodeChecker(padded_36))
                    
                    padded_44 = "\n".join(l.ljust(44, '<')[:44] for l in mrz_lines[-2:])
                    checkers.append(TD3CodeChecker(padded_44))
                    checkers.append(MRVACodeChecker(padded_44))
                    
                parsed_fields = None
                mrz_type = ""
                
                for checker in checkers:
                    try:
                        parsed = checker.fields()
                        # If it didn't throw an exception, it's structurally valid enough for mrz package!
                        parsed_fields = parsed
                        mrz_type = type(checker).__name__.replace("CodeChecker", "")
                        break
                    except Exception:
                        continue
                        
                if parsed_fields:
                    mrz_data_dict = {
                        "mrz_type": mrz_type,
                        "document_type": getattr(parsed_fields, "document_type", ""),
                        "country": getattr(parsed_fields, "country", ""),
                        "document_number": getattr(parsed_fields, "document_number", ""),
                        "surname": getattr(parsed_fields, "surname", ""),
                        "given_names": getattr(parsed_fields, "name", getattr(parsed_fields, "given_names", "")),
                        "nationality": getattr(parsed_fields, "nationality", ""),
                        "date_of_birth": getattr(parsed_fields, "birth_date", ""),
                        "sex": getattr(parsed_fields, "sex", ""),
                        "expiration_date": getattr(parsed_fields, "expiry_date", ""),
                        "personal_number": getattr(parsed_fields, "optional_data", ""),
                    }
        except Exception as e:
            logger.warning(f"MRZ parsing error: {e}")
            pass
        
        elapsed = time.time() - start_time
        logger.info(f"OCR completed in {elapsed:.2f}s. Extracted {len(text_blocks)} blocks.")
        
        return {
            "text_blocks": text_blocks,
            "full_text": full_text,
            "average_confidence": avg_conf,
            "total_blocks": len(text_blocks),
            "structured_data": structured_data,
            "mrz_data": mrz_data_dict
        }
    
    except Exception as e:
        logger.error(f"OCR Error: {str(e)}")
        raise OcrServiceError(f"OCR failed: {str(e)}")
