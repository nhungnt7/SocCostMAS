import os
from langchain_openai import ChatOpenAI

class LLMClient:
    def __init__(self, **kwargs):

        # check if the OpenAI API key is set in the environment variables
        if 'OPENAI_API_KEY' in os.environ:
            api_key = os.environ['OPENAI_API_KEY']
        else:
            raise ValueError("OpenAI API key is not set in the environment variables.")
        
        self.client = ChatOpenAI(
            api_key = api_key,
            **kwargs
        )

    def get_client(self):
        return self.client

