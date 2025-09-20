# app.py
"""
Streamlit app: GenAI Medical Prescription (Hugging Face model: ibm-granite/granite-3.2-2b-instruct)
Notes:
 - This app calls the Hugging Face Inference API. Set your HF API key in the sidebar.
 - OUTPUT IS FOR EDUCATIONAL / DRAFT PURPOSES ONLY. Not a substitute for professional medical advice.
"""

import streamlit as st
import requests
import json
import textwrap
from typing import Dict, Any

st.set_page_config(page_title="AI Medical Prescription (Draft)", layout="centered")

APP_TITLE = "AI Medical Prescription — Draft Generator"
DEFAULT_MODEL = "ibm-granite/granite-3.2-2b-instruct"
HUGGINGFACE_API = "https://api-inference.huggingface.co/models/"

# -------------------
# Helper functions
# -------------------
def call_hf_inference(model: str, hf_api_key: str, prompt: str, params: Dict[str, Any] = None) -> str:
    """Call Hugging Face Inference API text generation endpoint and return generated text."""
    headers = {"Authorization": f"Bearer {hf_api_key}"} if hf_api_key else {}
    endpoint = HUGGINGFACE_API + model
    payload = {"inputs": prompt}
    if params:
        payload["parameters"] = params
    # Use a reasonable timeout
    try:
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
    except requests.exceptions.HTTPError as e:
        # Attempt to return API error message if present
        try:
            return f"ERROR: {resp.status_code} - {resp.text}"
        except Exception:
            return f"ERROR: {e}"
    except Exception as e:
        return f"ERROR: {e}"

    # Hugging Face sometimes returns a list of dicts or plain text; handle commons cases
    try:
        data = resp.json()
        # If HF returns a list with generated_text field(s)
        if isinstance(data, list):
            # e.g. [{"generated_text": "..."}]
            if "generated_text" in data[0]:
                return "\n".join(item.get("generated_text", "") for item in data)
            # or a single string in list
            return " ".join(str(item) for item in data)
        # If HF returns {"generated_text": "..."}
        if isinstance(data, dict) and "generated_text" in data:
            return data["generated_text"]
        # else fallback to text
        return resp.text
    except ValueError:
        # Not JSON
        return resp.text

def build_prompt(patient: Dict[str, str], clinical: Dict[str, str], instructions: Dict[str, Any]) -> str:
    """
    Build a controlled prompt asking the model to return a structured prescription draft.
    The model is instructed to produce output in JSON (ONLY) with these fields:
      - diagnosis (list or short text)
      - prescription (list of medications with fields: name, dose, route, frequency, duration, indication)
      - non_pharm (non-pharmacologic advices)
      - cautions (drug interactions, red flags)
      - follow_up (when to follow-up)
      - confidence (low/medium/high) and uncertainty_explanation
      - rationale (brief clinical reasoning)
    """
    p = textwrap.dedent(f"""
    You are a clinical drafting assistant. Produce a DRAFT medical prescription in JSON ONLY.
    This is for educational/draft purposes ONLY — include clear uncertainty and recommend clinician review.
    Patient information:
    Name: {patient.get('name','<redacted>')}
    Age: {patient.get('age','')}
    Sex: {patient.get('sex','')}
    Weight: {patient.get('weight','')}
    Allergies: {patient.get('allergies','None reported')}
    Chronic conditions: {patient.get('chronic','None reported')}

    Clinical presentation:
    Chief complaint: {clinical.get('chief_complaint','')}
    History of present illness: {clinical.get('hpi','')}
    Vitals / exam (if provided): {clinical.get('vitals','')}
    Relevant labs / investigations: {clinical.get('labs','')}

    Instructions for output:
    1) Return JSON ONLY. Do NOT provide any extra prose outside the JSON.
    2) Fields required:
       - diagnosis: short list (max 3) with provisional certainty (e.g., "Likely", "Possible").
       - prescription: an array of medication objects:
           {{ "name": "...", "dose": "...", "route": "...", "frequency": "...", "duration": "...", "indication": "...", "notes": "..." }}
       - non_pharm: array of non-drug recommendations
       - cautions: list of red flags, contraindications, allergy warnings, monitoring needs
       - follow_up: suggested timing for follow-up and tests
       - confidence: "low"/"medium"/"high" and explanation in "uncertainty_explanation"
       - rationale: brief reasoning tying findings to treatment
    3) If information is missing, state it explicitly in the JSON under "missing_info".
    4) DO NOT invent definitive diagnoses or medication doses for pediatric/complex cases — state uncertainty.
    5) Use conservative, typical adult dosing ranges and avoid controlled substances; when unsure, prefer "refer to clinician".
    6) INCLUDE a top-line "disclaimer" field reminding clinician review and that this is not a prescription.
    7) Keep the JSON parseable and valid.

    Now generate the JSON draft based on the data above.
    """).strip()
    return p

def try_parse_json(text: str) -> Any:
    """Attempt to find and parse JSON in the model output; if fails return raw text."""
    # Some models may include surrounding text; try to find the first '{' and parse from there.
    try:
        start = text.index("{")
        # find last closing brace
        end = text.rfind("}")
        json_text = text[start:end+1]
        return json.loads(json_text)
    except Exception:
        # fallback: try full-string parse
        try:
            return json.loads(text)
        except Exception:
            return None

# -------------------
# Sidebar: config
# -------------------
st.sidebar.title("Configuration")
st.sidebar.markdown("Provide your Hugging Face API key (required for the hosted model).")
hf_api_key = st.sidebar.text_input("Hugging Face API Key", type="password")
model_choice = st.sidebar.text_input("Model (Hugging Face repo name)", value=DEFAULT_MODEL)
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
max_tokens = st.sidebar.slider("Max new tokens", min_value=64, max_value=1024, value=400, step=32)
st.sidebar.markdown("---")
st.sidebar.markdown("**IMPORTANT:** Generated content is a DRAFT. Always verify with a licensed clinician before prescribing.")

# -------------------
# Main UI
# -------------------
st.title(APP_TITLE)
st.markdown(
    """
    This app drafts a **medical prescription**
