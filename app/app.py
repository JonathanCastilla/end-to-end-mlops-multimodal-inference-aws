from scripts.data_model import NLP_data_input, NLP_data_ouput, AV_data_input, AV_data_output
from scripts import s3_bucket as s3
from fastapi import FastAPI
from fastapi import Request
import uvicorn
import os
from transformers import pipeline # Hugging Face library to load and run the NLP model
import torch                      # PyTorch, the backend framework for the ML model
from transformers import AutoImageProcessor # The AutoImageProcessor class from the transformers 
# library is used to automatically load the appropriate image processor for a given model checkpoint.
import io
import requests
from PIL import Image
from fastapi import HTTPException
import time
import socket

app = FastAPI()

### --- DOWNLOAD ML MODELS FROM AWS S3 BUCKET --- ###

# ==========================================
# CONSTANTS & SETUP
# ==========================================
# Define the S3 infrastructure details and where files will live locally
MODEL_NAMES = [
    'tinybert-sentiment-analysis',
    'tinybert-disaster-tweet',
    'vit-human-pose-classification'
] # ML model names

# Using os.path.join is best practice for file paths
LOCAL_PATHS = [os.path.join('ml-models', model_name) for model_name in MODEL_NAMES] 

for local_path, model_name in zip(LOCAL_PATHS, MODEL_NAMES):
    # Check if directory does NOT exist OR if it is empty
    if not os.path.isdir(local_path) or len(os.listdir(local_path)) == 0:
        
        # Ensure the directory actually exists before trying to download into it
        os.makedirs(local_path, exist_ok=True)
        
        s3.download_dir(local_path=local_path, model_name=model_name)

### --- END DOWNLOAD PROCESS --- ###

# Define the model checkpoint for the pre-trained image classification model. 
# In this case, we are using the "google/vit-base-patch16-224-in21k" model, 
# which is a Vision Transformer (ViT) model pre-trained on the ImageNet-21k dataset.
# model_ckpt = "google/vit-base-patch16-224-in21k" # "microsoft/swinv2-tiny-patch4-window16-256"
# image_processor = AutoImageProcessor.from_pretrained(model_ckpt, use_fast=True) # Load the image processor for the specified model checkpoint.
image_processor = AutoImageProcessor.from_pretrained(LOCAL_PATHS[2], use_fast=True, local_files_only=True) # Load the image processor for the specified model checkpoint.

def load_model(model_path, task, image_processor):
    """
    Loads the Hugging Face text-classification pipeline into memory.
    """
    # Automatically utilize a GPU if one is available, otherwise default to CPU
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    # Initialize the pipeline pointing to our locally downloaded model
    classifier = pipeline(task, model=model_path, device=device, image_processor=image_processor)
    
    return classifier, device

sentiment_analysis_model, _ = load_model(model_path=LOCAL_PATHS[0], task='text-classification', image_processor = None)
tweet_disaster_model, _= load_model(model_path=LOCAL_PATHS[1], task='text-classification', image_processor=None)
human_pose_model, device  = load_model(model_path=LOCAL_PATHS[2], task='image-classification', image_processor=image_processor)

@app.get("/")
def root():
    return f"Hello! {socket.gethostname()}"

@app.post("/api/v1/get_sentiment_classification")
def sentiment_analysis(data : NLP_data_input):
    start = time.time()
    result = sentiment_analysis_model(data.text)
    end = time.time()
    prediction_time = int((end - start) * 1000)
    
    labels = [x['label'] for x in result]
    scores = [x['score'] for x in result]
    
    output = NLP_data_ouput(model_name=MODEL_NAMES[0],
                            text=data.text,
                            labels=labels,
                            scores=scores,
                            prediction_time=prediction_time)
    
    return output

@app.post("/api/v1/get_disaster_tweet_classification")
def disaster_tweet_classification(data : NLP_data_input):
    start = time.time()
    result = tweet_disaster_model(data.text)
    end = time.time()
    
    prediction_time = int((end - start)*1000)

    labels = [x['label'] for x in result]
    scores = [x['score'] for x in result]
    
    output = NLP_data_ouput(model_name=MODEL_NAMES[1],
                            text=data.text,
                            labels=labels,
                            scores=scores,
                            prediction_time=prediction_time)
    return output

@app.post("/api/v1/get_human_pose_classification")
def human_pose_classification(data: AV_data_input):
    try:
        # 1. Simulate a web browser to prevent blocking (User-Agent)
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        
        # Variables to accumulate results from ALL images
        all_labels = []
        all_scores = []
        total_prediction_time = 0
        
        # Iterate over each URL received in the list
        for url_item in data.url:
            url_cleaned = str(url_item)
            response = requests.get(url_cleaned, headers=headers, timeout=10)
            response.raise_for_status()
            
            # 2. Convert the downloaded bytes into a compatible image format
            imagen_pil = Image.open(io.BytesIO(response.content))
            
            # 3. Pass the in-memory image to the model
            start = time.time()
            result = human_pose_model(imagen_pil)
            end = time.time()
            
            # Accumulate the prediction time for this iteration
            total_prediction_time += int((end - start) * 1000)
            
            # Extract ONLY the top label and score (the first item in the result list)
            if result:
                all_labels.append(result[0]['label'])
                all_scores.append(result[0]['score'])
            else:
                # Fallback in case the model returns an empty list (no pose detected)
                all_labels.append("unknown")
                all_scores.append(0.0)
            
        # 4. Construct the final output with the accumulated data
        output = AV_data_output(
            model_name=MODEL_NAMES[2],
            url=data.url,  # Return the complete list of processed URLs
            labels=all_labels,
            scores=all_scores,
            prediction_time=total_prediction_time
        )
        
        return output

    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=400, detail=f"Network error while downloading the image: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error while processing the image: {str(e)}")
    
if __name__ == '__main__':
    uvicorn.run(app="app:app", port=5000, reload=True)

