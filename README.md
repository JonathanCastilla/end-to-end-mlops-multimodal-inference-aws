# Multimodal Inference AWS Serving: End-to-end Pipeline, NLP & Vision Transformers

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-232F3E?style=flat&logo=amazon-aws&logoColor=white)

A robust, scalable, and containerized Machine Learning pipeline serving Natural Language Processing (NLP) and Computer Vision models. This project features a **FastAPI** backend for high-performance inference, a **Streamlit** frontend for interactive user testing, and is fully orchestrated with **Docker Compose** and **NGINX**. It is designed for seamless deployment to **AWS Fargate** (via ECR/ECS) for serverless, low-latency scaling.

## 👨‍💻 Author
- **Jonathan Eduardo Castilla Zamora** | Bionics Engineer | AI Engineer

## 🚀 Key Features

*   **Dynamic Model Loading:** ML model weights (TinyBERT, ViT) are securely downloaded directly from AWS S3 buckets on container startup using Boto3.
*   **Multi-Modal Inference APIs:**
    *   *Sentiment Analysis* (Text)
    *   *Disaster Tweet Classification* (Text)
    *   *Human Pose Classification* (Vision)
*   **Cloud-Native Storage Workflow:** The Streamlit frontend securely uploads user-provided images to S3 and generates time-expiring pre-signed URLs. The FastAPI backend fetches the image directly via this URL for inference, eliminating heavy base64 payload transfers over the REST API.
*   **Data Validation:** Strict JSON payload validation utilizing Pydantic models.
*   **High Performance:** Optimized internal networking and inference routing with an NGINX reverse proxy.

## 📁 Project Structure

The repository follows a microservices architecture layout:

```text
.
├── .aws/                   # Local AWS credentials mapping (git-ignored)
├── app/                    # Backend Service (FastAPI)
│   ├── scripts/
│   │   ├── __init__.py
│   │   ├── data_model.py   # Pydantic classes for REST API Data Validation
│   │   └── s3_bucket.py    # Boto3 logic: Download models & Generate pre-signed URLs
│   ├── app.py              # Main FastAPI application and Hugging Face pipelines
│   └── requirements.txt    # Backend dependencies
├── main/                   # Frontend Service (Streamlit)
│   ├── main.py             # Streamlit UI logic & API consumption
│   └── requirements.txt    # Frontend dependencies
├── docker-compose.yml      # Multi-container orchestration (App, UI, NGINX)
├── Dockerfile              # Backend Dockerfile
├── Dockerfile.nginx        # Reverse proxy Dockerfile
├── Dockerfile.streamlit    # Frontend Dockerfile
├── nginx.conf              # NGINX configuration and upstream routing
└── readme.md               # Project documentation
```

## ⚙️ Architecture & Workflow
- **Frontend (Streamlit)**: The user inputs text or uploads an image via the web interface. If an image is uploaded, s3_bucket.py pushes it to an AWS S3 bucket and returns a temporary pre-signed URL.

- **API Gateway (NGINX)**: Routes traffic and load-balances requests securely within the Docker network.

- **Backend (FastAPI)**: Validates incoming requests using the classes defined in data_model.py. Text requests are routed directly to the NLP pipelines. For images, the backend utilizes the pre-signed URL to download the bytes into memory and processes them through the Vision Transformer.

- **Inference (Transformers/PyTorch)**: Models classify the multimodal data and return the top labels, confidence scores, and execution times.

## 📊 Performance & Load Testing

| Task / Metric | AWS EC2 + NGINX (Monolithic) | AWS Fargate (Serverless) | Improvement |
| --- | --- | --- | --- |
| TinyBERT Sentiment | 122 ms | 6 ms | ~95% faster |
| Disaster Tweet Classification | 130 ms | 5 ms | ~96% faster |
| Human Pose Classifier | 500 ms | 306 ms | ~38% faster |
| Concurrent Avg Response | 1520 ms | ~400 ms | ~73% latency reduction |
| Total Test Duration | 1m 42s | < 35s | Highly optimized |

### 🔑 Key Takeaways
- **Serverless Fargate orchestration** drastically outperformed monolithic EC2 deployments in latency and throughput.

- **TinyBERT & Disaster Tweet models** saw near‑instant inference (~95–96% faster).

- **Pose classification** improved moderately (~38%), showing heavier models still benefit but less dramatically.

- **Concurrency handling** was far more efficient, cutting average response latency by ~73%.

- **Overall test duration** dropped from nearly 2 minutes to under 35 seconds, highlighting scalability and optimization gains.

This kind of benchmarking strongly supports moving toward serverless architectures for ML inference workloads, especially when low latency and high concurrency are critical.

## 🛠️ Local Setup & Installation
**Prerequisites**
- Docker & Docker Compose installed on your machine.

- An active AWS Account with an S3 bucket configured and an IAM user with programmatic access (Access Key & Secret Key).

    1. **Configure AWS Credentials**

    - Create a hidden .aws folder in the root directory. Ensure this folder remains in your .gitignore to prevent leaking secrets. Add your credentials file:

        ```Ini, TOML
        [default]
        aws_access_key_id = YOUR_ACCESS_KEY
        aws_secret_access_key = YOUR_SECRET_KEY
        region = YOUR_REGION
        ```

    2. **Build and Run Containers**

    - Execute the following command in the root directory to build the images and spin up the architecture:

        ```bash
        docker-compose up --build
        ```

        - **Note**: Startup may take a few minutes on the very first run. The healthcheck in `docker-compose.yml` provides a grace period while the FastAPI container downloads the necessary `.safetensors` model weights from S3 into the local `/app/ml-models/ directory`.


    3. **Access the Services**
    - **Streamlit Interactive Frontend**: http://localhost:8501

    - **FastAPI Documentation (Swagger UI)**: http://localhost/docs

## 📝 Documentation Notes
Character Encoding for Log Exports: When extending this pipeline to generate markdown documentation or export tabular data (such as CSV request logs), ensure the output process explicitly uses the `utf-8-sig` encoding parameter. This guarantees the correct rendering of Spanish accents and special characters across all downstream applications and platforms.
