# 📚 DocuMind AI — Intelligent Document & Study Assistant

DocuMind AI is a Generative AI-powered PDF assistant that allows users to upload documents, ask questions, generate summaries, create study notes, and generate MCQ quizzes.

## Features

- PDF document upload and processing
- Document question answering using Retrieval-Augmented Generation (RAG)
- TF-IDF-based document retrieval
- Gemini API integration
- Automatic fallback across configured Gemini models
- AI document summarization
- Study notes generation
- MCQ quiz generation
- AI task routing
- Interactive Streamlit interface

## Tech Stack

- Python
- Streamlit
- Google Gemini API
- Retrieval-Augmented Generation (RAG)
- TF-IDF
- Scikit-learn
- NumPy
- PyPDF

## Installation

1. Clone the repository.
2. Install dependencies:

   `pip install -r requirements.txt`

3. Create a `.env` file and add:

   `GEMINI_API_KEY=your_api_key_here`

4. Run the application:

   `python -m streamlit run app.py`

## How It Works

1. Upload one or multiple PDF documents.
2. DocuMind extracts text from the documents.
3. Text is divided into chunks.
4. TF-IDF retrieves relevant chunks based on the user's question.
5. Gemini generates a response using the retrieved context.
6. Users can also generate summaries, study notes and quizzes.

## Project

Built as a Generative AI capstone project using Python, Streamlit, RAG and the Gemini API.