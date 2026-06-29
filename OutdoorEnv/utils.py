import os

import numpy as np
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
                        scene = self.scene = pandaApp.loader.loadModel(model_path)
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

                # print(self.gridStep)
                # print(self.subdiv)
                # print(adjustedstep)
                # print(self.gridStep / self.subdiv)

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


def get_room(
    floor_size_x=10,
    floor_size_z=10,
    ceiling_height=5,
    lr_wallpos=4,
    fb_wallpos=4,
    lr_wall_length=4,
    fb_wall_length=4,
):
    # model = createPlane('test-plan',100,100,5,5)

    floor_subdiv_color = (0.65, 0.65, 0.65, 0.5)
    floor_div_color = (0.15, 0.15, 0.15, 1)

    floor_size_x /= 2
    floor_size_z /= 2

    wall_height = ceiling_height / 2
    # wall_length = floor_size_z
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
        zsize=lr_wall_length,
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
        zsize=lr_wall_length,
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

    fwall_grid = ThreeAxisGrid(
        ysize=wall_height,
        zsize=0,
        xsize=fb_wall_length,
        gridstep=1,
        subdiv=5,
        grid_color=lwall_color,
        subdiv_color=lwall_color,
        x_axis_color=lwall_color,
        y_axis_color=lwall_color,
        z_axis_color=lwall_color,
    ).create()
    fwall_grid.setZ(fb_wallpos)
    fwall_grid.setY(wall_height)

    bwall_grid = ThreeAxisGrid(
        ysize=wall_height,
        zsize=0,
        xsize=fb_wall_length,
        gridstep=1,
        subdiv=5,
        grid_color=rwall_color,
        subdiv_color=rwall_color,
        x_axis_color=rwall_color,
        y_axis_color=rwall_color,
        z_axis_color=rwall_color,
    ).create()
    bwall_grid.setZ(-fb_wallpos)
    bwall_grid.setY(wall_height)

    ceiling_grid.reparentTo(floor_grid)
    lwall_grid.reparentTo(floor_grid)
    rwall_grid.reparentTo(floor_grid)
    fwall_grid.reparentTo(floor_grid)
    bwall_grid.reparentTo(floor_grid)
    return floor_grid


class TextBox:
    """
    A class for displaying dynamic textboxes in 3d

    """

    def __init__(self, text_string="", scale=(2, 0.1, 2)):
        """
        A class for displaying dynamic text boxes in 3d for z-up-right coordinate system.

        usage:\n
        text_box =  TextBox(scale=(1,0.1,1))\n
        text_box.update('Hello!\\\\n My Name is blah')  # Updates generic text for the box\n
        text_box.put_3d_coords(1,2.222,3.3)  # Puts/updates 3d coordinates in text box\n


        :param text_string: initial value of text string
        :param scale: x,y,z scale for z-upright system
        """
        self._text = text = panda3d.core.TextNode("text")
        text.setTextColor(0, 0, 0, 1)
        text.setFrameColor(0, 0, 0, 1)
        margin = (1, 1, 0.3, 0.3)
        text.setFrameAsMargin(*margin)
        text.setFrameLineWidth(2)
        text.setCardColor(1, 1, 1, 0.5)
        text.setCardAsMargin(*margin)
        text.setCardDecal(True)
        # font = text.get_font()
        font = base.loader.loadFont(
            "res/fonts/HelveticaNeue Thin.ttf", pixelsPerUnit=100
        )
        font.setRenderMode(panda3d.core.TextFont.RMSolid)

        text.set_font(font)
        text.set_usage_hint(panda3d.core.GeomEnums.UH_stream)

        text3d = panda3d.core.NodePath(text)
        text3d.setScale(*scale)
        text3d.setTwoSided(True)
        text3d_fixed_origin = panda3d.core.NodePath("text-3d-fixed-origin")
        text3d.reparentTo(text3d_fixed_origin)
        self.scale = scale
        self.text3d = text3d
        # self.text3d.setPos(0,0,10)
        self.text3d_fixed_origin = text3d_fixed_origin
        self.update_text(text_string=text_string)

    def update_text(self, text_string):
        """
        Call this function in taskmanager callback to update textbox

        :param text_string:
        :return:
        """
        self._text.set_text(text_string)
        text_width = self._text.get_width()
        text_height = self._text.get_height()
        if text_width is not np.nan and text_height is not np.nan:
            self.text3d.setX(-text_width * self.scale[0] / 2)
            self.text3d.setZ(text_height * self.scale[2] / 2)
            self.text3d.setPos(self.text3d, 0, 0, -1)
            self._text.update()

    def put_3d_coords(self, x, y, z):
        """
        Call this function in taskmanager callback to update or put new 3d coordinates

        :param x:
        :param y:
        :param z:
        :return:
        """

        text = "X = {: .2f}\nY = {: .2f}\nZ = {: .2f}".format(x, y, z)
        self.update_text(text)

    def get_node(self):
        return self.text3d_fixed_origin


if __name__ == "__main__":
    # model = Models()
    # model.adelade_model_loader(
    #     "/home/mautisim/projects/3denv/OutdoorEnv/data/3dmesh/adelade", None, None
    # )
    from direct.directbase import DirectStart

    base = DirectStart.base
    # room_grid = get_room()
    # room_grid.reparentTo(base.render)

    text_box = TextBox(scale=(1, 0.2, 1))

    text_box.put_3d_coords(0, 0, 0)
    text3d = text_box.get_node()
    axis = P3DCreateAxes()
    axis.reparentTo(text3d)

    text3d.reparentTo(base.render)
    base.cam.setPos(10, 10, 10)
    base.cam.lookAt(text3d)
    base.setBackgroundColor(0.75, 0.75, 0.75)
    i = 0

    # d_light_0 = panda3d.core.DirectionalLight('pointLight')
    # d_light_0.setColor((1, 1, 1, 1))
    # # point_light.attenuation = (1, 0, 1)
    # dLightNP_0 = base.render.attachNewNode(d_light_0)
    # dLightNP_0.setPos(1, 3.5, 1.7)
    # dLightNP_0.lookAt(text_box)
    # base.render.setLight(dLightNP_0)
    def text_box_cb(task):
        global i
        text_box.put_3d_coords(i, i, i)
        print(text_box._text.text_scale)
        i += 1
        return task.again

    base.taskMgr.doMethodLater(1, text_box_cb, "text_update")
    base.run()
