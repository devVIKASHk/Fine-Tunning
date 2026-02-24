"""
Script to test the fine-tuned legal summarizer model
"""
import os
from dotenv import load_dotenv
load_dotenv()

os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import warnings
warnings.filterwarnings('ignore')

# Configuration
BASE_MODEL = "winglian/Llama-2-3b-hf"
ADAPTER_PATH = "./legal_summarizer"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")
print("Loading model and adapter...")

try:
    # Load the base model
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map=DEVICE,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        trust_remote_code=True
    )
    
    # Load the LoRA adapter
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model = model.eval()
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    
    print("✓ Model and adapter loaded successfully!\n")
    
except Exception as e:
    print(f"✗ Error loading model: {e}")
    print("Please make sure the adapter path is correct and all dependencies are installed.")
    exit(1)


def summarize_legal_document(text, max_length=150):
    """
    Summarize a legal document using the fine-tuned model
    
    Args:
        text: Legal document text to summarize
        max_length: Maximum length of the summary
    
    Returns:
        Summary string
    """
    try:
        # Prepare the prompt
        prompt = f"Summarize the following legal document:\n\n{text}\n\nSummary:"
        
        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        
        # Generate summary
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_length,
                num_beams=4,
                early_stopping=True,
                temperature=0.7,
                do_sample=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode
        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the summary part
        if "Summary:" in summary:
            summary = summary.split("Summary:")[-1].strip()
        
        return summary
    
    except Exception as e:
        return f"Error during summarization: {e}"


# Test with sample legal text
sample_legal_text = """
In the case of John Smith versus ABC Corporation, the plaintiff filed a lawsuit claiming 
wrongful termination and breach of employment contract. The defendant, ABC Corporation, 
claims the termination was justified due to performance issues. After hearing arguments 
from both parties and reviewing evidence, the court finds that the plaintiff was indeed 
wrongfully terminated without proper notice as required by the employment agreement. 
The company failed to follow its own termination procedures outlined in the employee handbook. 
Furthermore, the evidence shows that the plaintiff's performance was satisfactory and there 
were no documented performance issues prior to termination. The court hereby orders ABC 
Corporation to pay the plaintiff $250,000 in damages, plus attorney fees, and reinstate 
the employee to their former position or an equivalent role with the same salary and benefits.
"""

print("=" * 80)
print("LEGAL DOCUMENT SUMMARIZATION TEST")
print("=" * 80)

print("\n--- Original Legal Document ---")
print(sample_legal_text)

print("\n--- Generated Summary ---")
summary = summarize_legal_document(sample_legal_text,max_length=200)
print(summary)

print("\n" + "=" * 80)
print("Test completed!")
print("=" * 80)
