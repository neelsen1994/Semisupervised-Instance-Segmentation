from minio import Minio
from tqdm import tqdm
import dotenv
import os


def open_minio(access_key: str, secret_key: str, minio_api_host: str) -> Minio:
    try:
        minio_client = None
        if access_key and secret_key and minio_api_host:
            print("Creating MinIO-Client with given credentials")
            minio_client = Minio(
                minio_api_host, access_key=access_key, secret_key=secret_key)
        return minio_client
    except (BaseException, Exception) as e:
        print("Failed to create MinIO-Client")
        raise e


def get_file(minio_client: Minio, bucket_name: str, object_name: str):
    if object_name.endswith('.jpg'):

        # Sanitize object name
        #file_name = object_name.replace(':', '_')
        file_name = object_name

        # Get base name without extension
        base_name = os.path.splitext(os.path.basename(file_name))[0]
        
        # Construct path to annotation file
        annotation_path = os.path.join('.', 'tmp', 'labels', base_name + '.txt')

        # Check if annotation file exists
        if os.path.exists(annotation_path):
            #print("Downloading file:", file_name)
            minio_client.fget_object(bucket_name, object_name, file_name)
        else:
            print(f"Skipping {file_name}: No annotation found at {annotation_path}")

        #print("Downloading file:", file_name)
#
        #minio_client.fget_object(bucket_name, object_name, file_name)


def main():
    # load the dot env file from .env
    dotenv.load_dotenv('.env')

    access_key = os.getenv('MINIO_ACCESS_KEY')
    secret_key = os.getenv('MINIO_SECRET_KEY')
    client = open_minio(access_key, secret_key, minio_api_host='pki-s3.fit.fraunhofer.de')
    bucket_name = os.getenv('MINIO_BUCKET')
    prefix = os.getenv('MINIO_PREFIX')
    objects = client.list_objects(bucket_name, prefix=prefix, recursive=True)
    print('start downloading files')
    for i, obj in tqdm(enumerate(objects)):
        get_file(minio_client=client, bucket_name=bucket_name, object_name=obj.object_name)
    print('finished downloading files')


if __name__ == '__main__':
    main()