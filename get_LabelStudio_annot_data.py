from label_studio_sdk import Client
import time
import zipfile
from sppc.tools.helper import Helper
from loguru import logger
import os

def read_token():
    with open('./token', 'r') as file:
        for line in file:
            API_KEY = line.strip()
        return API_KEY

# Connect to the Label Studio API and check the connection

def create_ls_client(label_studio_url, api_key):
    ls_client = Client(url=label_studio_url, api_key=api_key)
    ls_client.check_connection()
    return ls_client


def get_export_id(project):
    export_result = project.export_snapshot_create(
        title='export-01',
        task_filter_options={
            'view': 1,
            'finished': 'only',  # include all finished tasks (is_labeled = true)
            'annotated': 'only',  # include all tasks with at least one not skipped annotation
        }
    )
    export_id = export_result['id']
    return export_id


def download_snapshot(project, export_id, export_type, extract_folder):
# Wait until the snapshot is ready
    while project.export_snapshot_status(export_id).is_in_progress():
        time.sleep(1.0)

# Download the snapshot
    status, zip_file_path = project.export_snapshot_download(
        export_id=export_id,
        export_type=export_type,
        path=extract_folder  # Ensure resources (images) are downloaded
    )
    return status, zip_file_path


def extract_zipfile(extract_folder, status, zip_file_path):
    with zipfile.ZipFile(f'{extract_folder}/{zip_file_path}', 'r') as zip_ref:
        zip_ref.extractall(extract_folder)

    logger.info(f'Status of the export is {status}.\nFile path is {zip_file_path}')


def fetch_project_data(ls_client: Client, project_id: int, export_type: str, extract_folder: str, rename_export: str | None = None) -> None:
    """Fetches files from LabelStudio Project, with export_type-format in extract_folder"""
    logger.info(f"fetching Project {project_id} Data | export_type: {export_type}")
    project = ls_client.get_project(project_id)
    export_id = get_export_id(project)
    status, zip_file_path = download_snapshot(project, export_id, export_type, extract_folder)
    if rename_export and "JSON" in export_type:
        os.rename(f"{extract_folder}/{zip_file_path}", f"{extract_folder}/{rename_export}")
        zip_file_path = rename_export
    logger.debug(f"downloaded Data to {extract_folder}/{zip_file_path} | Status: {status}")
    try:
        extract_zipfile(extract_folder, status, zip_file_path)
    except zipfile.BadZipFile:
        logger.warning(f"File {extract_folder}/{zip_file_path} is not a zip file")
    


if __name__ == '__main__':
    params = Helper.parse_params()["get_data"]
    Helper.create_dir_if_not_exists(params['extract_folder'])
    api_key = read_token()
    ls_client = create_ls_client(params['ls_url'], api_key)

    # Weigh Project
    fetch_project_data(ls_client=ls_client, project_id=params["yolo"]["project_id"], export_type=params["yolo"]["export_type"], extract_folder=params["extract_folder"])
    # Weigh_Count Project
    #fetch_project_data(ls_client=ls_client, 
    #                   project_id=params["count"]["project_id"], 
    #                   export_type=params["count"]["export_type"], 
    #                   extract_folder=params["extract_folder"], 
    #                   rename_export=params["count"]["export_name"])