mtl_path = '/home/mautisim/Projects/3denv/OutdoorEnv/data/3dmesh/Tile-73-55-1-1/Tile-73-55-1-1.obj.mtl'
output_str = ""
with open(mtl_path) as mfile:
    for line in  mfile.readlines():
        if "new" in line:
            print(line)
        if line.startswith('map_Kd'):
            line = line.replace('\\','/')
            # print(line)
        output_str+=line
with open(mtl_path,'w') as mfile:
    mfile.write(output_str)

