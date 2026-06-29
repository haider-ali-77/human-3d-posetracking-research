# pragma preload ShowBase


from direct.showbase.ShowBase import ShowBase
import panda3d.core
import GUI.gui
import GUI.filehandler
import OutdoorEnv.utils
from panda3d.core import loadPrcFile
import OutdoorEnv.state_transition

loadPrcFile("config/Config.prc")


class pandaApp(ShowBase):
    def __init__(self):
        ShowBase.__init__(self)

        # Vars
        self.modelsOrientationY = 1
        self.modelsOrientationZup = 0
        # GUI
        self.startGUI()
        # Graphics
        self.render.setShaderAuto()
        # Models
        # mydir = os.path.abspath(sys.path[0])
        models_dir = "models/outdoor/faux_city/GM Big City"  # Y1Zup0
        # models_dir = "models/human"
        print(models_dir)
        self.models = self.loadModels(models_dir=models_dir)

        # Cam Setup

        self.fixModelOrientation()

        print("Done")
        self.spatial_mapping_started = False
        self.mainFSM = OutdoorEnv.state_transition.MainFSM("MainFSM")
        self.start_orbital_cam_control()

    def start_orbital_cam_control(self):
        self.mainFSM.request("OrbitalCamControl", self)

    def start_zed_cam_control(self):
        self.mainFSM.request("ZedCamControl", self.camera)

    def start_spatial_mapping(self):
        self.mainFSM.request("DedicatedSpatialMapping")

    def fixModelOrientation(self):
        if self.modelsOrientationZup == 1:
            self.models_node.setP(90)

    def loadModels(self, models_dir):
        model_util = OutdoorEnv.utils.Models()
        model_util.direct_load_formats = ["obj"]
        model_util.converter(basedir=models_dir)
        self.models_node = self.render.attachNewNode("models_node")
        models = model_util.loader(
            basedir=models_dir, rootNode=self.models_node, pandaApp=self
        )
        return models

    def startGUI(self):
        guiApp = GUI.gui.UIApp(self)
        guiApp.run()

    def addFog(self, color=(1, 1, 1), intensity=0.0001):
        myFog = panda3d.core.Fog("Fog Name")
        myFog.setColor(*color)
        myFog.setExpDensity(intensity)
        self.render.setFog(myFog)

    def place_camera(self, cam_dict: dict, refNode=None):
        if refNode is None:
            refNode = self.render
        for key, value in cam_dict.items():
            if key == "X":
                self.camera.setX(refNode, value)
            if key == "Y":
                self.camera.setY(refNode, value)
            if key == "Z":
                self.camera.setZ(refNode, value)
            if key == "H":
                self.camera.setH(refNode, value)
            if key == "P":
                self.camera.setP(refNode, value)
            if key == "R":
                self.camera.setR(refNode, value)
            if key == "Fx":
                mat = self.lens.getUserMat()
                mat = panda3d.core.LMatrix4f(mat)
                mat[0][0] = value
                mat[1][1] = value
                print(mat)
                self.lens.setUserMat(mat)


app = pandaApp()
app.run()
