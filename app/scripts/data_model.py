# Accept the input params / data payload
# ouput the score, class, latency

from pydantic import BaseModel
from pydantic import EmailStr, HttpUrl

class NLP_data_input(BaseModel):
    text : list[str]
    user_id : EmailStr
    
class AV_data_input(BaseModel):
    url : list[HttpUrl]
    user_id : EmailStr

class NLP_data_ouput(BaseModel):
    model_name : str
    text : list[str]
    labels : list[str]
    scores : list[float]
    prediction_time : float
 
class AV_data_output(BaseModel):
    model_name : str
    url : list[HttpUrl]
    labels : list[str]
    scores : list[float]
    prediction_time : float   
    