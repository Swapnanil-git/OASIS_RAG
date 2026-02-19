"""
Responsible for:
1. Pre chunk text normalisation
2. Post chunk semantic cleaning
3. Noise removal
4. Whitespace Normalisation
5. Control character stripping
"""
import re
from typing import Optional
#---------Public API------------------#

def preprocess_document_content(binary_content:bytes)->str:
    if binary_content is None:
        return " "
    #Safe decode
    try:
        text = binary_content.decode("utf-8",errors="ignore")
    except Exception:
        text = str(binary_content)
    text = remove_null_bytes(text)
    text = normalize_line_endings(text)
    text = remove_control_characters(text)
    text = normalize_whitespace(text)
    return text.strip()

def clean_chunk_text(text:str)->str:
    if text is None:
        return ""
    text = strip_document_noise(text)
    text = normalize_whitespace(text)
    return text.strip()


#---------Document Helpers -----------#
def remove_null_bytes(text:str)->str:
    return text.replace("\x00","")

def normalize_line_endings(text:str)->str:
    text = text.replace("\r\n","\n")
    text = text.replace("\r","\n")
    return text

def remove_control_characters(text:str)-> str:
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

def normalize_whitespace(text:str)->str:
#    text = re.sub(r"[]{2,}", " ", text)
    text = re.sub(r" {2,}", " ", text)
#    text = text.sub(r"\n{3,}","\n\n",text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text

#---------Chunk Level Cleaning-------#

def strip_document_noise(text:str)->str:
    #Remove page numbers
    text = re.sub(r"Page\s+\d+\s+(of|/)\s+\d+","",text,flags=re.IGNORECASE)
    return text

