import json
import re
import tempfile
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from unstructured.partition.auto import partition

# -----------------------------
# Model configuration
# -----------------------------
MODEL_ID = "microsoft/phi-2"  # ✅ Recommended lightweight model

def get_device_dtype():
    if torch.cuda.is_available():
        return "cuda", torch.float16
    elif torch.backends.mps.is_available():
        return "mps", torch.float32
    else:
        return "cpu", torch.float32

device, dtype = get_device_dtype()

@st.cache_resource(show_spinner=True)
def load_model(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if device != "cpu" else None
    )
    return tokenizer, model

tokenizer, model = load_model(MODEL_ID)

# -----------------------------
# Role-based JD templates and skill banks
# -----------------------------
ROLE_JD_TEMPLATES = {
    "QA": """Role: QA Automation Engineer
Responsibilities:
- Design and implement automated tests for web and API using Python and Selenium/Playwright.
- Integrate tests into CI/CD pipelines and report results.
Requirements:
- Skills: Python, Selenium or Playwright, API Testing, CI/CD, PyTest, Agile, JIRA.
- Experience: 2+ years in test automation.
""",
    "Business Analyst": """Role: Business Analyst
Responsibilities:
- Gather, document, and analyze business requirements with stakeholders.
- Facilitate Agile ceremonies and maintain backlogs in JIRA/Confluence.
Requirements:
- Skills: Stakeholder management, Requirements gathering, Agile, JIRA, SQL, Documentation, Communication.
- Experience: 2+ years as a BA.
""",
    "UI/UX": """Role: UI/UX Designer
Responsibilities:
- Create wireframes, prototypes, and user flows; conduct user research and usability testing.
- Collaborate with product and engineering to deliver accessible designs.
Requirements:
- Skills: Figma, Wireframing, Prototyping, User Research, Accessibility, HTML/CSS basics.
- Experience: 2+ years in UI/UX.
"""
}

ROLE_SKILL_BANKS = {
    "QA": ["Python", "Selenium", "Playwright", "API Testing", "CI/CD", "PyTest", "Agile", "JIRA"],
    "Business Analyst": ["Stakeholder management", "Requirements gathering", "Agile", "JIRA", "SQL", "Documentation", "Communication"],
    "UI/UX": ["Figma", "Wireframing", "Prototyping", "User Research", "Accessibility", "HTML", "CSS"]
}

# -----------------------------
# File parsing
# -----------------------------
def parse_resume_file(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
    elements = partition(filename=tmp_path)
    text = "\n".join([el.text for el in elements if getattr(el, "text", None)])
    return text.strip()

# -----------------------------
# Prompting and generation
# -----------------------------
def build_prompt(resume_text: str, jd_text: str, role: str):
    return f"""
You are a resume screening assistant.
Evaluate the candidate resume against the job description for the role: {role}.

Resume:
{resume_text}

Job Description:
{jd_text}

Return ONLY:
1) A single JSON object with:
{{
  "suitable": true or false,
  "score": float between 0 and 1,
  "missing_skills": array of strings
}}
2) On the next line, a short explanation starting with: Explanation:
Assistant:
""".strip()

def generate_completion(prompt: str, max_new_tokens: int = 512, temperature: float = 0.4, top_p: float = 0.9):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=tokenizer.eos_token_id
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text

def extract_json_and_explanation(text: str):
    json_match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    explanation_match = re.search(r"Explanation:\s*(.*)", text, flags=re.DOTALL)

    parsed_json = None
    explanation = None

    if json_match:
        json_block = json_match.group(0)
        try:
            parsed_json = json.loads(json_block)
        except Exception:
            safe = json_block.replace("True", "true").replace("False", "false")
            safe = re.sub(r",\s*}", "}", safe)
            try:
                parsed_json = json.loads(safe)
            except Exception:
                parsed_json = {"suitable": False, "score": 0.0, "missing_skills": []}

    if explanation_match:
        explanation = explanation_match.group(1).strip()

    return parsed_json, explanation

def refine_missing_skills(resume_text: str, role: str, model_missing: list):
    bank = ROLE_SKILL_BANKS.get(role, [])
    tl = resume_text.lower()
    detected = [s for s in bank if s.lower() in tl]
    missing = [s for s in bank if s not in detected]
    merged = sorted(list(set((model_missing or []) + missing)))
    return merged

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Resume Screening", page_icon="📄", layout="centered")
st.title("📄 Resume Screening Dashboard")

st.caption("Local inference with Hugging Face Transformers (phi-2). No API keys required.")

role = st.selectbox("Select role", ["Select...", "QA", "Business Analyst", "UI/UX"], index=0)

if role != "Select...":
    st.subheader("Job Description (prefilled, editable)")
    jd_prefill = ROLE_JD_TEMPLATES.get(role, "")
    jd_text = st.text_area("Edit the JD as needed", value=jd_prefill, height=220)

    st.subheader("Upload resume (PDF, DOCX, TXT)")
    uploaded = st.file_uploader("Upload resume file", type=["pdf", "docx", "txt"])

    if uploaded and jd_text.strip():
        if st.button("Run Screening"):
            with st.spinner("Parsing resume and screening..."):
                resume_text = parse_resume_file(uploaded)
                prompt = build_prompt(resume_text, jd_text, role)
                output_text = generate_completion(prompt)
                result_json, explanation = extract_json_and_explanation(output_text)
                refined_missing = refine_missing_skills(resume_text, role, result_json.get("missing_skills", []) if result_json else [])

            st.subheader("Outcome")
            if result_json and result_json.get("suitable", False):
                st.success("✅ Proceed for interview")
                score = result_json.get("score", 0)
                st.caption(f"Match Score: {score:.2f}")
            else:
                st.error("❌ Not suitable")
                score = (result_json or {}).get("score", 0.0)
                st.write(f"**Match Score:** {score:.2f}")
                if refined_missing:
                    st.write("**Missing Skills:** " + ", ".join(refined_missing))

            if explanation:
                st.subheader("Explanation")
                st.write(explanation)
else:
    st.info("Select a role to load a prefilled JD and reveal the resume upload.")