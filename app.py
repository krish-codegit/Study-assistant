import os
import gradio as gr
from google import genai
from pypdf import PdfReader


def extract_pdf_text(pdf_file) -> str:
    if pdf_file is None:
        return ""
    reader = PdfReader(pdf_file.name)
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {idx}]\n{text.strip()}")
    return "\n\n".join(pages)


def study_assistant(api_key: str, study_notes: str, pdf_file, mode: str, question: str) -> str:
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        return "Please enter your Gemini API key (or set GEMINI_API_KEY) to run the study assistant."

    pdf_text = extract_pdf_text(pdf_file)
    combined_material = "\n\n".join(
        part for part in [(study_notes or "").strip(), pdf_text] if part
    )

    if not combined_material:
        return "Please paste some study notes or upload a PDF first."

    combined_material = combined_material[:24000]

    mode_instructions = {
        "Explain Simply": "Explain the core ideas clearly for a student learning this for the first time. Use short sections and concrete examples.",
        "Flashcards": "Create 6 active-recall flashcards formatted as Q: ... / A: ... based only on the study material.",
        "Practice Quiz": "Create 5 quiz questions (mix of short-answer and multiple choice) with answers hidden at the bottom so the student can test themselves.",
        "Ask a Question": f"Answer the student's specific question using the study material and cite page numbers when available: {(question or '').strip() or 'Summarize the main takeaways.'}",
    }

    prompt = f"""You are a helpful study engineering assistant.
Task: {mode_instructions.get(mode, mode_instructions["Explain Simply"])}

Study Material:
{combined_material}
"""

    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    
    return response.text or "No response returned."


with gr.Blocks(title="Effective Study Assistant") as demo:
    gr.Markdown("# Effective Study Assistant")
    gr.Markdown("Paste study notes or upload a PDF, pick a study mode, and practice active learning.")

    api_key_input = gr.Textbox(
        label="Gemini API Key (optional if GEMINI_API_KEY is set in your environment)",
        type="password",
        placeholder="Paste your API key here for local testing",
    )
    with gr.Row():
        notes_input = gr.Textbox(
            label="Paste Study Notes",
            lines=8,
            placeholder="Paste lecture notes, textbook paragraphs, or definitions here...",
        )
        pdf_input = gr.File(
            label="Or Upload a Study PDF",
            file_types=[".pdf"],
        )

    mode_input = gr.Radio(
        choices=["Explain Simply", "Flashcards", "Practice Quiz", "Ask a Question"],
        value="Explain Simply",
        label="Study Mode",
    )
    question_input = gr.Textbox(
        label="Your Question (used when 'Ask a Question' is selected)",
        placeholder="e.g., What is the difference between active recall and re-reading?",
    )
    run_btn = gr.Button("Generate Study Aid", variant="primary")
    output_box = gr.Textbox(label="Study Output", lines=14)

    run_btn.click(
        fn=study_assistant,
        inputs=[api_key_input, notes_input, pdf_input, mode_input, question_input],
        outputs=output_box,
    )

if __name__ == "__main__":
    import os

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )