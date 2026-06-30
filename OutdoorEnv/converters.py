import trimesh
import panda3d
import os


def trimesh_exporter(import_path,export_path):
    """This function loads objects of supported types (tested with wavefront obj format) and exports them to trimesh supported types
    e.g. glb,glTF etc.

    Args:
        import_path (str): path of 3d object to import
        export_path (str): path where to store the 3d object

    Returns:
        Bool: True if export is successful
    """
    fuze_trimesh = trimesh.load(import_path)
    export = fuze_trimesh.export(export_path)
    return export is not None

def dae2egg(input_path,output_path):
    cmd = f"dae2egg {input_path} {output_path}"        
    os.system(cmd)
