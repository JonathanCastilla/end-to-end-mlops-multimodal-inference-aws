import os                         # Used for local file and directory management
import boto3                      # AWS SDK for Python to interact with the S3 bucket

# ==========================================
# CONSTANTS & SETUP
# ==========================================
# Define the S3 infrastructure details and where files will live locally
BUCKET_NAME = 'mlops-edjonnhycastt'

# Initialize the AWS S3 client to handle the download requests
s3 = boto3.client('s3', region_name='us-east-2')

# ==========================================
# CORE FUNCTIONS
# ==========================================
def download_dir(local_path, model_name):
    """
    Downloads an entire directory tree from an AWS S3 bucket to local storage.
    """
    s3_prefix = "ml-models/" + str(model_name) + "/" # From where it is going to download the model.
    # Ensure the base local directory exists; exist_ok=True prevents errors if it does
    os.makedirs(local_path, exist_ok=True)
    
    # Use a paginator to safely handle S3 prefixes that might contain hundreds of files
    paginator = s3.get_paginator('list_objects_v2')
    
    # Iterate through the pages of results returned by S3
    for result in paginator.paginate(Bucket=BUCKET_NAME, Prefix=s3_prefix):
        if 'Contents' in result:
            for key in result['Contents']:
                s3_key = key['Key'] # The exact path of the file in S3
                
                # Calculate what the local file path should be to mirror the S3 structure
                local_file = os.path.join(local_path, os.path.relpath(s3_key, s3_prefix))
                
                # Create any necessary subdirectories for the current file
                os.makedirs(os.path.dirname(local_file), exist_ok=True)
                
                # Download the actual file from S3 to the local filesystem
                s3.download_file(BUCKET_NAME, s3_key, local_file)
                
# Generar una URL fresca que expire en 1 hora (3600 segundos)
'''
Las URLs firmadas tienen parámetros estrictos (AWSAccessKeyId, Signature y Expires). 
Si la URL se corta, pierde algún caracter al guardarse en la base de datos o al pasarse 
mediante FastAPI, AWS la rechazará inmediatamente con un error 400

'''

def upload_image_to_s3(file_name, s3_prefix="ml-images", object_name=None):
    if object_name is None:
        object_name = os.path.basename(file_name)
    
    object_name = f"{s3_prefix}/{object_name}"
    
    s3.upload_file(file_name, BUCKET_NAME, object_name)
    
    response = s3.generate_presigned_url(ClientMethod='get_object', 
                                         Params={
                                             "Bucket": BUCKET_NAME,
                                             "Key": object_name,
                                         },
                                         ExpiresIn=600)
    
    return response