from config import *
import boto3
from botocore.client import Config
from typing import Any
from rich import print


class BucketManager:
    def __init__(self):
        self.client = boto3.client(
            "s3",
            endpoint_url=STORAGE_ENDPOINT,
            aws_access_key_id=STORAGE_ACCESS_KEY,
            aws_secret_access_key=STORAGE_SECRET_KEY,
        )

    def list_files(self, folder_path: str) -> list:
        response = self.client.list_objects_v2(
            Bucket=BUCKET_NAME, Prefix=folder_path)
        # print(response.status)
        contents = response.get("Contents", [])
        if len(contents) == 0:
            return []
        objects = [obj['Key']
                   for obj in contents if not obj['Key'].endswith("/")]
        return objects
    def download_file(self , remote_path : str , local_path:str )-> None :
        self.client.download_file(BUCKET_NAME , remote_path , local_path)
        print("Downloaded to:", local_path)
    def upload_file(self, remote_path: str , local_path: str ): 
        self.client.upload_file(local_path , BUCKET_NAME , remote_path)
        print(f"✅ Uploaded '{local_path}' to '{remote_path}'")
