from google import genai
import requests
import PyPDF2
import io
import gradio as gr

# Modify the function to accept the API key as an input
def download_and_summarize_pdf(pdf_url, api_key):
    try:
        # Initialize Gemini AI client with the user's API key
        client = genai.Client(api_key=api_key)
        
        # Download PDF file
        response = requests.get(pdf_url)
        response.raise_for_status()  # Raise an exception for bad status codes
        
        # Read PDF content
        pdf_file = io.BytesIO(response.content)
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        
        # Extract text from all pages
        text_content = ""
        for page in pdf_reader.pages:
            text_content += page.extract_text()
        
        # Generate summary using Gemini AI
        ai_response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                "Please provide a comprehensive summary of the following text:",
                text_content
            ]
        )
        
        return ai_response.text
    
    except requests.exceptions.RequestException as e:
        return f"Error downloading PDF: {str(e)}"
    except Exception as e:
        return f"Error processing PDF: {str(e)}"

# Create Gradio interface with an API key input
demo = gr.Interface(
    fn=download_and_summarize_pdf,
    inputs=[
        gr.Textbox(label="Enter PDF URL", placeholder="https://example.com/document.pdf"),
        gr.Textbox(label="Enter Your API Key", type="password")  # Added API Key input
    ],
    outputs=gr.Textbox(label="Summary"),
    title="PDF Summarizer with Gemini AI",
    description="Enter the URL of a PDF file and your API key to get an AI-generated summary."
)

if __name__ == "__main__":
    demo.launch(share=True)
