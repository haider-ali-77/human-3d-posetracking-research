import os

import panda3d.core
import trimesh
from direct.showbase.DirectObject import DirectObject

from OutdoorEnv import converters


class Models(DirectObject):
    def __init__(self):
        self.direct_load_formats = ["bam", "egg", "glb", "3ds"]
        self.convert_formats = ["obj", "dae"]
        self.convert_map = {"obj": "glb", "dae": "egg"}

    def loader(self, basedir, rootNode, pandaApp, callback=None):
        i = 0
        self.rootNode = rootNode
        self.scenes = []
        self.callback = callback

        for root, dirs, files in os.walk(basedir):
            for filename in files:
                if filename.split(".")[-1] in self.direct_load_formats:
                    print(f"{i}: Loading  {filename}")
                    model_path_py = os.path.join(root, filename)
                    model_path = panda3d.core.Filename.fromOsSpecific(model_path_py)
                    if i == 0:
                        scene = self.scene = pandaApp.loader.loadModel(model_path,noCache=True)
                        print(scene.getPos())
                        if callback is not None:
                            callback(self.scene, model_path_py)
                        self.scene.reparentTo(rootNode)
                        self.scenes.append(scene)
                    else:

                        scene = pandaApp.loader.loadModel(
                            model_path, callback=self.async_model_helper
                        )
                    i += 1
        return self.scenes

    def adelade_model_loader(self, basedir, rootNode, pandaApp):
        import pandas as pd  # noqa

        df = pd.read_csv(os.path.join(basedir, "How_to_fix_broken_Origins.csv"))
        city_mapping = {}
        for index, row in df.iterrows():
            city_mapping[row["BLOCK"]] = [
                row["Move X By… Metres"],
                row["Move Y By… Metres"],
                row["Move Z by… Metres"],
            ]

        def callback(scene, model_path):
            # scene.setScale(100)
            model_path = model_path.split("/")[-2]

            for key, val in city_mapping.items():

                if key == model_path:
                    return False
                    X, Y, Z = val
                    Xc, Yc, Zc = Y, Z, -X
                    print(key, model_path)
                    scene.setPos(scene, Xc, Yc, Zc)
                    print("Setting new pos: ", (Xc, Yc, Zc))
            return True

        return self.loader(basedir, rootNode, pandaApp, callback=callback)

    def converter(self, basedir):
        for root, dirs, files in os.walk(basedir):
            for filename in files:
                if self._approve_convert(filename, files):
                    print("Converting: ", root, filename)
                    if filename.endswith(".dae"):
                        converters.dae2egg(
                            os.path.join(root, filename),
                            os.path.join(root, filename[:-4] + ".egg"),
                        )
                    if filename.endswith(".obj"):
                        converters.trimesh_exporter(
                            os.path.join(root, filename),
                            os.path.join(root, filename[:-3] + "glb"),
                        )

    def _approve_convert(self, filename, files):
        for dotextension in self.convert_formats:
            if filename.split(".")[-1].lower() == dotextension:
                for ddotextension in self.direct_load_formats:
                    if filename[:-3] + ddotextension in files:
                        return False
                return True

    def async_model_helper(self, model):
        print(f"Async Loaded {model}")
        loadModel = True
        if self.callback is not None:
            loadModel = self.callback(model, str(model.node().getFullpath()))
        if loadModel:
            model.reparentTo(self.rootNode)
        # print(model.getBounds())
        self.scenes.append(model)
        return True


def P3DCreateAxes(lineThickness=1, axrange=10.0):
    ls = panda3d.core.LineSegs()
    ls.setThickness(lineThickness)

    # X axis
    ls.setColor(1.0, 0.0, 0.0, 1.0)
    ls.moveTo(0.0, 0.0, 0.0)
    ls.drawTo(axrange, 0.0, 0.0)

    # Y axis
    ls.setColor(0.0, 1.0, 0.0, 1.0)
    ls.moveTo(0.0, 0.0, 0.0)
    ls.drawTo(0.0, axrange, 0.0)

    ls.setColor(0, 0.8, 0.8, 0.01)
    ls.moveTo(0.0, 0.0, 0.0)
    ls.drawTo(0.0, -axrange, 0.0)

    # Z axis
    ls.setColor(0.0, 0.0, 1.0, 1.0)
    ls.moveTo(0.0, 0.0, 0.0)
    ls.drawTo(0.0, 0.0, axrange)

    ls.setColor(0.2, 0.2, 0.5, 0.01)
    ls.moveTo(0.0, 0.0, 0.0)
    ls.drawTo(0.0, 0.0, -axrange)

    node = ls.create()
    return panda3d.core.NodePath(node)


def get_model_uv(model_path):
    mesh = trimesh.load(model_path)
    return mesh.visual.uv


def createPlane(name, width, height, numXSegments, numYSegments):
    maker = panda3d.core.CardMaker("grid")
    maker.setFrame(0, 1, 0, 1)
    np = panda3d.core.NodePath(name)
    dx = 1.0 / numXSegments
    dy = 1.0 / numXSegments
    u = 0.0
    for x in range(numXSegments):
        v = 0.0
        for y in range(numYSegments):
            maker.setUvRange(
                panda3d.core.Point2(u, v), panda3d.core.Point2(u + dx, v + dy)
            )
            v += dy
            node = np.attachNewNode(maker.generate())
            node.setHpr(0, -90, 0)
            node.setPos(
                float(x) - float(numXSegments) / 2,
                float(y) - float(numYSegments) / 2,
                0,
            )
        u += dx
    np.setScale(float(width) / numXSegments, float(height) / numYSegments, 1)
    np.flattenStrong()
    return np


class ThreeAxisGrid:
    """
      Three Axis Coordinate Plane Grid Class (ThreeAxisGrid)
    Mathew Lloyd AKA 'Forklift', August 2008
    'matthewadamlloyd@gmail.com'

    The grid can be created with any number of axis planes in mind.
    Simply set size values for the planes you wish to use. Sizes of
    zero will be ignored. By default, you can create single and three
    plane setups. Use plane visibility to disable any planes you don't
    need to acheive a 2 plane setup.

    To create a grid, first create an instance of this class. Then call
    its 'create' method to create the grid based on the class member
    variables. 'create' will return a NodePath instance that must be
    parented to 'render' in order to acheive visibility. Once the grid
    is created, its settings cannot be changed as the 'create' method
    generates the geometry procedurally using Panda's LineSeg class.
     If another grid or a different grid is needed, create a new
    instance of the ThreeAxisGrid class and setup as described above.

    A 'refresh' method is planned for a future version. This method
    would allow you to change a ThreeAxisGrid instance's settings,
    then recreate the geometry without changing the
    parentNodePath of the instance.

    ThreeAxisGrid class member variables are as follows:
    'xsize' is the x axis length in units of the grid
    'ysize' is the y axis length in units of the grid
    'zsize' is the z axis lenght in units of the grid
    'gridstep' is the spacing in units at which primary grid lines
        will be drawn
    'subdiv' is the number used to subdivide the main (gridstep based)
        grid lines for drawing secondary grid lines example: if the
        primary grid lines are drawn every 10 units, and subdivision
        is set at 4, then secondary grid lines will be drawn
        every 2.5 units
    'XYPlaneShow' and so forth: used to disable a plane with the
        creation of 2 plane grids in mind. 1 is on, 0 is off.
    'endCapLinesShow' is used to turn grid border edges on or off.
        1 is on, 0 is off.
    'xaxiscolor' and so forth: axis colors are defaulted to the
        Maya standard axis colors
    'gridcolor' is the RGB color of the primary grid lines,
        defaulted to black
    'subdivcolor' is the RGB color of the secondary grid lines,
        defaulted to dark gray
    'axisThickness' and so forth: sets the thickness of the
        respective component's lines
    'parentNode' and 'parentNodePath' are used to contain
        the three LineSeg instance nodes and paths

    """

    def __init__(
        self,
        xsize=50,
        ysize=50,
        zsize=50,
        gridstep=10,
        subdiv=10,
        x_axis_color=(1, 0, 0, 1),
        y_axis_color=(0, 1, 0, 1),
        z_axis_color=(0, 0, 1, 1),
        grid_color=(0, 0, 0, 1),
        subdiv_color=(0.35, 0.35, 0.35, 1),
        axis_thickness=1,
        grid_thickness=1,
        subdiv_thickness=1,
    ):

        # Init passed variables
        self.XSize = xsize
        self.YSize = ysize
        self.ZSize = zsize
        self.gridStep = gridstep
        self.subdiv = subdiv

        # Init default variables

        # Plane and end cap line visibility (1 is show, 0 is hide)
        self.XYPlaneShow = 1
        self.XZPlaneShow = 1
        self.YZPlaneShow = 1
        self.endCapLinesShow = 1

        # Alpha variables for each plane
        # self.XYPlaneAlpha = 1
        # self.XZPlaneAlpha = 1
        # self.YZPlaneAlpha = 1

        # Colors (RGBA passed as a VBase4 object)
        self.XAxisColor = panda3d.core.VBase4(*x_axis_color)
        self.YAxisColor = panda3d.core.VBase4(*y_axis_color)
        self.ZAxisColor = panda3d.core.VBase4(*z_axis_color)
        self.gridColor = panda3d.core.VBase4(*grid_color)
        self.subdivColor = panda3d.core.VBase4(*subdiv_color)

        # Line thicknesses (in pixels)
        self.axisThickness = axis_thickness
        self.gridThickness = grid_thickness
        self.subdivThickness = subdiv_thickness

        # Axis, grid, and subdiv lines must be seperate LineSeg
        # objects in order to allow different thicknesses.
        # The parentNode groups them together for convenience.
        # All may be accessed individually if necessary.
        self.parentNode = None
        self.parentNodePath = None
        self.axisLinesNode = None
        self.axisLinesNodePath = None
        self.gridLinesNode = None
        self.gridLinesNodePath = None
        self.subdivLinesNode = None
        self.subdivLinesNodePath = None

        # Create line objects
        self.axisLines = panda3d.core.LineSegs()
        self.gridLines = panda3d.core.LineSegs()
        self.subdivLines = panda3d.core.LineSegs()

    def create(self):

        # Set line thicknesses
        self.axisLines.setThickness(self.axisThickness)
        self.gridLines.setThickness(self.gridThickness)
        self.subdivLines.setThickness(self.subdivThickness)

        if self.XSize != 0:
            # Draw X axis line
            self.axisLines.setColor(self.XAxisColor)
            self.axisLines.moveTo(-(self.XSize), 0, 0)
            self.axisLines.drawTo(self.XSize, 0, 0)

        if self.YSize != 0:
            # Draw Y axis line
            self.axisLines.setColor(self.YAxisColor)
            self.axisLines.moveTo(0, -(self.YSize), 0)
            self.axisLines.drawTo(0, self.YSize, 0)

        if self.ZSize != 0:
            # Draw Z axis line
            self.axisLines.setColor(self.ZAxisColor)
            self.axisLines.moveTo(0, 0, -(self.ZSize))
            self.axisLines.drawTo(0, 0, self.ZSize)

        # Check to see if primary grid lines should be drawn at all
        if self.gridStep != 0:

            # Draw primary grid lines
            self.gridLines.setColor(self.gridColor)

            # Draw primary grid lines metering x axis if any x-length
            if self.XSize != 0:

                if (self.YSize != 0) and (self.XYPlaneShow != 0):
                    # Draw y lines across x axis starting from center moving out
                    # XY Plane
                    for x in self.myfrange(0, self.XSize, self.gridStep):
                        self.gridLines.moveTo(x, -(self.YSize), 0)
                        self.gridLines.drawTo(x, self.YSize, 0)
                        self.gridLines.moveTo(-x, -(self.YSize), 0)
                        self.gridLines.drawTo(-x, self.YSize, 0)

                    if self.endCapLinesShow != 0:
                        # Draw endcap lines
                        self.gridLines.moveTo(self.XSize, -(self.YSize), 0)
                        self.gridLines.drawTo(self.XSize, self.YSize, 0)
                        self.gridLines.moveTo(-(self.XSize), -(self.YSize), 0)
                        self.gridLines.drawTo(-(self.XSize), self.YSize, 0)

                if (self.ZSize != 0) and (self.XZPlaneShow != 0):
                    # Draw z lines across x axis starting from center moving out
                    # XZ Plane
                    for x in self.myfrange(0, self.XSize, self.gridStep):
                        self.gridLines.moveTo(x, 0, -(self.ZSize))
                        self.gridLines.drawTo(x, 0, self.ZSize)
                        self.gridLines.moveTo(-x, 0, -(self.ZSize))
                        self.gridLines.drawTo(-x, 0, self.ZSize)

                    if self.endCapLinesShow != 0:
                        # Draw endcap lines
                        self.gridLines.moveTo(self.XSize, 0, -(self.ZSize))
                        self.gridLines.drawTo(self.XSize, 0, self.ZSize)
                        self.gridLines.moveTo(-(self.XSize), 0, -(self.ZSize))
                        self.gridLines.drawTo(-(self.XSize), 0, self.ZSize)

            # Draw primary grid lines metering y axis if any y-length
            if self.YSize != 0:

                if (self.YSize != 0) and (self.XYPlaneShow != 0):
                    # Draw x lines across y axis
                    # XY Plane
                    for y in self.myfrange(0, self.YSize, self.gridStep):
                        self.gridLines.moveTo(-(self.XSize), y, 0)
                        self.gridLines.drawTo(self.XSize, y, 0)
                        self.gridLines.moveTo(-(self.XSize), -y, 0)
                        self.gridLines.drawTo(self.XSize, -y, 0)

                    if self.endCapLinesShow != 0:
                        # Draw endcap lines
                        self.gridLines.moveTo(-(self.XSize), self.YSize, 0)
                        self.gridLines.drawTo(self.XSize, self.YSize, 0)
                        self.gridLines.moveTo(-(self.XSize), -(self.YSize), 0)
                        self.gridLines.drawTo(self.XSize, -(self.YSize), 0)

                if (self.ZSize != 0) and (self.YZPlaneShow != 0):
                    # Draw z lines across y axis
                    # YZ Plane
                    for y in self.myfrange(0, self.YSize, self.gridStep):
                        self.gridLines.moveTo(0, y, -(self.ZSize))
                        self.gridLines.drawTo(0, y, self.ZSize)
                        self.gridLines.moveTo(0, -y, -(self.ZSize))
                        self.gridLines.drawTo(0, -y, self.ZSize)

                    if self.endCapLinesShow != 0:
                        # Draw endcap lines
                        self.gridLines.moveTo(0, self.YSize, -(self.ZSize))
                        self.gridLines.drawTo(0, self.YSize, self.ZSize)
                        self.gridLines.moveTo(0, -(self.YSize), -(self.ZSize))
                        self.gridLines.drawTo(0, -(self.YSize), self.ZSize)

            # Draw primary grid lines metering z axis if any z-length
            if self.ZSize != 0:

                if (self.XSize != 0) and (self.XZPlaneShow != 0):
                    # Draw x lines across z axis
                    # XZ Plane
                    for z in self.myfrange(0, self.ZSize, self.gridStep):
                        self.gridLines.moveTo(-(self.XSize), 0, z)
                        self.gridLines.drawTo(self.XSize, 0, z)
                        self.gridLines.moveTo(-(self.XSize), 0, -z)
                        self.gridLines.drawTo(self.XSize, 0, -z)

                    if self.endCapLinesShow != 0:
                        # Draw endcap lines
                        self.gridLines.moveTo(-(self.XSize), 0, self.ZSize)
                        self.gridLines.drawTo(self.XSize, 0, self.ZSize)
                        self.gridLines.moveTo(-(self.XSize), 0, -(self.ZSize))
                        self.gridLines.drawTo(self.XSize, 0, -(self.ZSize))

                if (self.YSize != 0) and (self.YZPlaneShow != 0):
                    # Draw y lines across z axis
                    # YZ Plane
                    for z in self.myfrange(0, self.ZSize, self.gridStep):
                        self.gridLines.moveTo(0, -(self.YSize), z)
                        self.gridLines.drawTo(0, self.YSize, z)
                        self.gridLines.moveTo(0, -(self.YSize), -z)
                        self.gridLines.drawTo(0, self.YSize, -z)

                    if self.endCapLinesShow != 0:
                        # Draw endcap lines
                        self.gridLines.moveTo(0, -(self.YSize), self.ZSize)
                        self.gridLines.drawTo(0, self.YSize, self.ZSize)
                        self.gridLines.moveTo(0, -(self.YSize), -(self.ZSize))
                        self.gridLines.drawTo(0, self.YSize, -(self.ZSize))

        # Check to see if secondary grid lines should be drawn
        if self.subdiv != 0:

            # Draw secondary grid lines
            self.subdivLines.setColor(self.subdivColor)
            adjustedstep = self.gridStep / self.subdiv
            if self.XSize != 0:

                print(self.gridStep)
                print(self.subdiv)
                print(adjustedstep)
                print(self.gridStep / self.subdiv)

                if (self.YSize != 0) and (self.XYPlaneShow != 0):
                    # Draw y lines across x axis starting from center moving out
                    # XY
                    for x in self.myfrange(0, self.XSize, adjustedstep):
                        self.subdivLines.moveTo(x, -(self.YSize), 0)
                        self.subdivLines.drawTo(x, self.YSize, 0)
                        self.subdivLines.moveTo(-x, -(self.YSize), 0)
                        self.subdivLines.drawTo(-x, self.YSize, 0)

                if (self.ZSize != 0) and (self.XZPlaneShow != 0):
                    # Draw z lines across x axis starting from center moving out
                    # XZ
                    for x in self.myfrange(0, self.XSize, adjustedstep):
                        self.subdivLines.moveTo(x, 0, -(self.ZSize))
                        self.subdivLines.drawTo(x, 0, self.ZSize)
                        self.subdivLines.moveTo(-x, 0, -(self.ZSize))
                        self.subdivLines.drawTo(-x, 0, self.ZSize)

            if self.YSize != 0:

                if (self.YSize != 0) and (self.XYPlaneShow != 0):
                    # Draw x lines across y axis
                    # XY
                    for y in self.myfrange(0, self.YSize, adjustedstep):
                        self.subdivLines.moveTo(-(self.XSize), y, 0)
                        self.subdivLines.drawTo(self.XSize, y, 0)
                        self.subdivLines.moveTo(-(self.XSize), -y, 0)
                        self.subdivLines.drawTo(self.XSize, -y, 0)

                if (self.ZSize != 0) and (self.YZPlaneShow != 0):
                    # Draw z lines across y axis
                    # YZ
                    for y in self.myfrange(0, self.YSize, adjustedstep):
                        self.subdivLines.moveTo(0, y, -(self.ZSize))
                        self.subdivLines.drawTo(0, y, self.ZSize)
                        self.subdivLines.moveTo(0, -y, -(self.ZSize))
                        self.subdivLines.drawTo(0, -y, self.ZSize)

            if self.ZSize != 0:

                if (self.XSize != 0) and (self.XZPlaneShow != 0):
                    # Draw x lines across z axis
                    # XZ
                    for z in self.myfrange(0, self.ZSize, adjustedstep):
                        self.subdivLines.moveTo(-(self.XSize), 0, z)
                        self.subdivLines.drawTo(self.XSize, 0, z)
                        self.subdivLines.moveTo(-(self.XSize), 0, -z)
                        self.subdivLines.drawTo(self.XSize, 0, -z)

                if (self.YSize != 0) and (self.YZPlaneShow != 0):
                    # Draw y lines across z axis
                    # YZ
                    for z in self.myfrange(0, self.ZSize, adjustedstep):
                        self.subdivLines.moveTo(0, -(self.YSize), z)
                        self.subdivLines.drawTo(0, self.YSize, z)
                        self.subdivLines.moveTo(0, -(self.YSize), -z)
                        self.subdivLines.drawTo(0, self.YSize, -z)

        # Create ThreeAxisGrid nodes and nodepaths
        # Create parent node and path
        self.parentNode = panda3d.core.PandaNode("threeaxisgrid-parentnode")
        self.parentNodePath = panda3d.core.NodePath(self.parentNode)

        # Create axis lines node and path, then reparent
        self.axisLinesNode = self.axisLines.create()
        self.axisLinesNodePath = panda3d.core.NodePath(self.axisLinesNode)
        self.axisLinesNodePath.reparentTo(self.parentNodePath)

        # Create grid lines node and path, then reparent
        self.gridLinesNode = self.gridLines.create()
        self.gridLinesNodePath = panda3d.core.NodePath(self.gridLinesNode)
        self.gridLinesNodePath.reparentTo(self.parentNodePath)

        # Create subdivision lines node and path then reparent
        self.subdivLinesNode = self.subdivLines.create()
        self.subdivLinesNodePath = panda3d.core.NodePath(self.subdivLinesNode)
        self.subdivLinesNodePath.reparentTo(self.parentNodePath)

        return self.parentNodePath

    # Thanks to Edvard Majakari for this float-accepting range method
    def myfrange(self, start, stop=None, step=None):
        if stop is None:
            stop = float(start)
            start = 0.0
        if step is None:
            step = 1.0
        cur = float(start)
        while cur < stop:
            yield cur
            cur += step


def get_room(floor_size_x=10, floor_size_z=10, ceiling_height=5, lr_wallpos=3):
    # model = createPlane('test-plan',100,100,5,5)

    floor_subdiv_color = (0.65, 0.65, 0.65, 0.5)
    floor_div_color = (0.15, 0.15, 0.15, 1)

    floor_size_x /= 2
    floor_size_z /= 2

    wall_height = ceiling_height / 2
    wall_length = floor_size_z
    lwall_color = (232 / 255, 109 / 255, 211 / 255, 1)  # Purple
    rwall_color = (0.941, 0.917, 0.337, 1)  # yellow

    floor_grid = ThreeAxisGrid(
        xsize=floor_size_x,
        zsize=floor_size_z,
        ysize=0,
        gridstep=2,
        subdiv=5,
        grid_color=floor_div_color,
        subdiv_color=floor_subdiv_color,
        x_axis_color=floor_div_color,
        y_axis_color=floor_div_color,
        z_axis_color=floor_div_color,
    ).create()
    ceiling_grid = ThreeAxisGrid(
        xsize=floor_size_x,
        zsize=floor_size_z,
        ysize=0,
        gridstep=2,
        subdiv=5,
        grid_color=floor_div_color,
        subdiv_color=floor_subdiv_color,
        x_axis_color=floor_div_color,
        y_axis_color=floor_div_color,
        z_axis_color=floor_div_color,
    ).create()
    ceiling_grid.setY(ceiling_height)
    lwall_grid = ThreeAxisGrid(
        ysize=wall_height,
        zsize=wall_length,
        xsize=0,
        gridstep=1,
        subdiv=5,
        grid_color=lwall_color,
        subdiv_color=lwall_color,
        x_axis_color=lwall_color,
        y_axis_color=lwall_color,
        z_axis_color=lwall_color,
    ).create()
    lwall_grid.setX(-lr_wallpos)
    lwall_grid.setY(wall_height)
    rwall_grid = ThreeAxisGrid(
        ysize=wall_height,
        zsize=wall_length,
        xsize=0,
        gridstep=1,
        subdiv=5,
        grid_color=rwall_color,
        subdiv_color=rwall_color,
        x_axis_color=rwall_color,
        y_axis_color=rwall_color,
        z_axis_color=rwall_color,
    ).create()
    rwall_grid.setX(lr_wallpos)
    rwall_grid.setY(wall_height)
    ceiling_grid.reparentTo(floor_grid)
    lwall_grid.reparentTo(floor_grid)
    rwall_grid.reparentTo(floor_grid)
    return floor_grid


if __name__ == "__main__":
    # model = Models()
    # model.adelade_model_loader(
    #     "/home/mautisim/projects/3denv/OutdoorEnv/data/3dmesh/adelade", None, None
    # )
    from direct.directbase import DirectStart
    from OutdoorEnv.pymesh import OnlineMeshPanda
    import pickle
    import numpy as np

    base = DirectStart.base
    render = base.render
    with open("human_3d/ROMP/models/smpl/SMPL_NEUTRAL.pkl", "rb") as pfile:
        smpl_obj = pickle.load(pfile, encoding="latin1")
    uv = np.load("human_3d/ROMP/models/smpl/uv_table.npy")
    faces = smpl_obj["f"]
    verts = smpl_obj["v_template"]
    tex = base.loader.loadTexture("human_3d/ROMP/models/smpl/low_poly_grid.png")
    pmesh = OnlineMeshPanda(faces=faces, initial_vertices=verts, uv=uv)
    pnode = pmesh.node
    pmesh.render_node = base.render.attachNewNode(pnode)
    pmesh.render_node.setPos(10, 10, 10)
    matte_material = panda3d.core.Material()
    # matte_material.setRoughness(5.0)
    matte_material.setShininess(120)
    # matte_material.setEmission((1,1,1,1))
    matte_material.setAmbient((0, 1, 1, 1))
    pmesh.render_node.clearMaterial()
    pmesh.render_node.setMaterial(matte_material, 0)
    pmesh.render_node.setTexture(tex)

    # Create Ambient Light
    ambientLight = panda3d.core.AmbientLight("ambientLight")
    ambientLight.setColor((0.1, 0.1, 0.1, 1))
    ambientLightNP = render.attachNewNode(ambientLight)
    render.setLight(ambientLightNP)

    # Directional light 01
    directionalLight = panda3d.core.DirectionalLight("directionalLight")
    directionalLight.setColor((0.8, 0.8, 0.8, 1))
    directionalLightNP = render.attachNewNode(directionalLight)
    # This light is facing backwards, towards the camera.
    directionalLightNP.setHpr(180, -20, 0)
    render.setLight(directionalLightNP)

    # Directional light 02
    directionalLight = panda3d.core.DirectionalLight("directionalLight")
    directionalLight.setColor((0.8, 0.8, 0.8, 1))
    directionalLightNP = render.attachNewNode(directionalLight)
    # This light is facing forwards, away from the camera.
    directionalLightNP.setHpr(0, -20, 0)
    render.setLight(directionalLightNP)
    # room_grid = get_room()
    # room_grid.reparentTo(base.render)
    base.cam.setPos(pmesh.render_node, 0, 0, 5)
    base.setBackgroundColor(0, 1, 1)
    base.cam.lookAt(pmesh.render_node)

    base.run()
