# python -m streamlit run streamlit_app.py
# python -m streamlit run streamlit_app.py --server.enableXsrfProtection false

import streamlit as st
import requests
from app.scripts import s3_bucket as s3
import os

# Define the API endpoint
# Si estás en AWS, tomará la variable de entorno. Si estás en tu PC, usará el valor por defecto.
API_URL = os.getenv("API_URL", "http://fastapi-app:5000/api/v1/")

headers = {
  'Content-Type': 'application/json'
}

st.set_page_config(
    page_title="ML Model Serving Over REST API",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="auto",
)

st.title("🧠 ML Model Serving Over REST API")

MODEL_NAMES = ["TinyBERT Sentiment Classifier",
          "Tweet Disaster Classifier",
          "Human Pose Classifier"]

MODEL_APIs_METHODS = ["get_sentiment_classification",
                    "get_disaster_tweet_classification",
                    "get_human_pose_classification"]

model = st.selectbox(label="Select Model", 
                     options=MODEL_NAMES)

if model == MODEL_NAMES[0]:
    text = st.text_area(label="Enter your movie review", 
                        placeholder="Arrival transcends the limitations that so often govern the less creative examples of the subgenre, instead using it as a loose conceptual foundation upon which to build a theoretically-informed examination of what precisely ... makes us human.")
    user_id = st.text_input(label="Enter your USER_ID", 
                            placeholder="username@email.com")
    
    data = {
        "text": [text],
        "user_id": user_id
        }
    
    model_api = MODEL_APIs_METHODS[0]

elif model == MODEL_NAMES[1]:
    text = st.text_area(label="Enter your tweet", 
                        placeholder="A 2.1 magnitude earthquake occurred 9.32mi E of Seven Trees, CA. Details: eqbot.com/67H Map: eqbot.com/672...")
    user_id = st.text_input(label="Enter your USER_ID", 
                            placeholder="username@email.com")
    
    data = {
        "text": [text],
        "user_id": user_id
        }
    
    model_api = MODEL_APIs_METHODS[1]
    
elif model == MODEL_NAMES[2]:
    select_file = st.radio(label="Select image source", 
                           options=["Local file", "URL"])
    
    # Inicializamos url vacía para evitar errores más abajo si el usuario no ha subido nada
    url = "" 
    
    if select_file == "URL":
        url = st.text_input(label="Enter your image URL", 
                            placeholder="https://images.pexels.com/photos/1755385/pexels-photo-1755385.jpeg")
    else:
        image = st.file_uploader(label="Upload the image",
                                 type=["jpg", "jpeg", "png"])
        file_name = "images/temp.jpg"
        
        if image is not None:
            # 1. SOLUCIÓN AL ERROR EN FARGATE: Crear la carpeta si no existe
            os.makedirs(os.path.dirname(file_name), exist_ok=True)
            
            with open(file_name, mode="wb") as file:
                file.write(image.read())
            
            # 2. SOLUCIÓN LÓGICA: Esto DEBE ir adentro del if. 
            # Solo sube a S3 si realmente hay una imagen cargada.
            url = s3.upload_image_to_s3(file_name)
            
    
    user_id = st.text_input(label="Enter your user ID",
                            placeholder="username@email.com")
    
    # 3. Solo preparamos la data si ya tenemos un URL válido
    if url:
        data = {
            "url": [url],
            "user_id": user_id
        }
        model_api = MODEL_APIs_METHODS[2]
    
    
if st.button(label="Predict"):
    with st.spinner("Predicting... Please, wait"):
        response = requests.request(method="POST",
                                    url=API_URL+model_api,
                                    headers=headers,
                                    json=data)
        output = response.json()
        
    st.write(output)