import pyrender
import trimesh
from pathlib import Path
obj_path = Path('OutdoorEnv/data/3dmesh/Tile-64-66-1-1/Tile-64-66-1-1.obj')
print('Loading mesh')
fuze_trimesh = trimesh.load(obj_path)
print('Load complete')
print('Exporting mesh')

fuze_trimesh.export('OutdoorEnv/data/3dmesh/Tile-64-66-1-1-export/',filetype='obj')


print('Export Complete')
# col = trimesh.exchange.dae.export_collada(fuze_trimesh)
# print(col)
# scene = pyrender.Scene.from_trimesh_scene(fuze_trimesh)

# mesh = pyrender.Mesh.from_trimesh(fuze_trimesh)
# scene = pyrender.Scene()
# scene.add(mesh)
# pyrender.Viewer(scene)
