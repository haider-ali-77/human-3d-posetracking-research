import os
import shutil
import tempfile


def temporary_folder_creator(folder_name, delete_existing=True):
    tmpfolder = tempfile.gettempdir()
    folder_path = os.path.join(tmpfolder, folder_name)
    if delete_existing:
        shutil.rmtree(folder_path, ignore_errors=True)
    os.makedirs(folder_path, exist_ok=True)
    return folder_path
