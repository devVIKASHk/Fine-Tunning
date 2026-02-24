# Legal Document Summarizer

## Overview

This project implements a fine-tuned AI model for summarizing legal documents using the Llama-2-3B model with LoRA (Low-Rank Adaptation) via the PEFT library. It leverages Hugging Face Transformers to generate concise summaries of legal texts, such as court cases or contracts. The model is designed for efficiency and can run on CPU or GPU.

The project includes a test script (`test_summarizer.py`) to demonstrate the summarization functionality with a sample legal document.

## Features

- **Fine-Tuned Model**: Based on Llama-2-3B, adapted for legal summarization tasks.
- **Efficient Inference**: Uses PEFT for lightweight fine-tuning and fast generation.
- **Configurable Summaries**: Adjustable maximum summary length and generation parameters.
- **Error Handling**: Robust handling of model loading and summarization errors.
- **Environment Management**: Loads API keys and configurations from a `.env` file.

## Requirements

- Python 3.8 or higher
- PyTorch (with CUDA support for GPU acceleration, optional)
- Hugging Face Transformers
- PEFT (Parameter-Efficient Fine-Tuning)
- python-dotenv
- A Hugging Face account with an access token (for downloading models)

## Installation

1. **Clone or Download the Project**:
   - Ensure the project folder is at `c:\Users\ASUS\OneDrive\Desktop\AgenticAi`.

2. **Set Up a Virtual Environment** (Recommended):
   ```
   python -m venv venv
   venv\Scripts\activate  # On Windows
   ```

3. **Install Dependencies**:
   ```
   pip install torch transformers peft python-dotenv
   ```
   - If using GPU, install PyTorch with CUDA: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118` (adjust for your CUDA version).

4. **Configure Environment Variables**:
   - Create a `.env` file in the project root.
   - Add your Hugging Face token: `HF_TOKEN=your_hugging_face_token_here`.
   - This token is required to access the base model.

5. **Download the Fine-Tuned Adapter**:
   - Ensure the adapter weights are in `./legal_summarizer` (relative to the project root). If not, train or obtain the adapter separately.

## Usage

1. **Run the Test Script**:
   - Open the project in VS Code.
   - Ensure the correct Python interpreter is selected (see VS Code's Python extension).
   - Run `test_summarizer.py`:
     ```
     python test_summarizer.py
     ```
   - This will load the model, summarize a sample legal document, and print the results.

2. **Using the Summarization Function**:
   - Import and use the `summarize_legal_document` function in your code:
     ```python
     from test_summarizer import summarize_legal_document
     
     text = "Your legal document text here..."
     summary = summarize_legal_document(text, max_length=150)
     print(summary)
     ```

3. **Customization**:
   - Modify `BASE_MODEL`, `ADAPTER_PATH`, or generation parameters in `test_summarizer.py` as needed.
   - For production use, integrate the model into a web app or API.

## Model Details

- **Base Model**: `winglian/Llama-2-3b-hf` (Llama-2 3B parameters).
- **Fine-Tuning**: LoRA adapter applied for legal summarization.
- **Device**: Automatically uses CUDA if available, otherwise CPU.
- **Generation Settings**: Beam search with temperature sampling for diverse summaries.

## Troubleshooting

- **Import Errors**: Ensure all packages are installed and the Python interpreter is correctly selected in VS Code.
- **Model Loading Issues**: Verify the `HF_TOKEN` in `.env` and internet connection for downloading models.
- **CUDA Errors**: If GPU issues occur, switch to CPU by setting `DEVICE = "cpu"`.
- **Adapter Not Found**: Confirm `./legal_summarizer` exists and contains the trained weights.

## Contributing

- Fork the repository and submit pull requests for improvements.
- Report issues or suggest features via GitHub issues.

## License

This project uses open-source models and libraries. Refer to the licenses of Llama-2, Transformers, and PEFT for details.

## Contact

For questions, reach out via the project repository or email.
