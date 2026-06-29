from panda3d.core import loadPrcFile, loadPrcFileData

loadPrcFile("../config/Config.prc")
from direct.showbase.ShowBase import ShowBase
import os
import sys
from panda3d.core import Thread, Filename
import time
from pathlib import Path
from panda3d.core import Vec4, Vec3, Quat
from direct.gui.DirectGui import DirectButton, DGG, DirectFrame
import converters
from DirectGuiExtension.DirectAutoSizer import DirectAutoSizer
from DirectGuiExtension.DirectGridSizer import DirectGridSizer
from cameraController import FirstPersonCamera
from rotate import CamRotate

# from kivy.uix.button import Button
# from panda3d_kivy.app import App
print("Threading Support: ", Thread.isThreadingSupported())
from pandac.PandaModules import WindowProperties

# class Example(App):
#     def build(self):
#         return Button(text='Hello, world!')


class MyApp(ShowBase):
    def __init__(self):
        ShowBase.__init__(self)

        self.mouseLook = FirstPersonCamera(self, self.cam, self.render)
        self.mouseLook.start()
        self.accept("tab", self.mouseLook.start)
        self.accept("escape", self.mouseLook.stop)
        # Load the environment model.
        # Get the location of the 'py' file I'm running:
        self.props = WindowProperties()
        mydir = os.path.abspath(sys.path[0])
        mydir = os.path.join(mydir, "data", "3dmesh")
        print(mydir)
        # Convert that to panda's unix-style notation.
        basedir = Filename(mydir).getFullpath()
        self.direct_load_formats = ["bam", "egg", "glb"]
        self.convert_formats = ["obj", "dae"]
        self.convert_map = {"obj": "glb", "dae": "egg"}
        self.keyMap = {
            "up": False,
            "down": False,
            "left": False,
            "right": False,
            "shoot": False,
            "zoomin": False,
            "zoomout": False,
            "rotate": False,
        }
        self.mouse_x = 0
        self.mouse_y = 0

        convert = True
        if convert:
            self.models_converter(basedir)

        i = 0
        self.scenes = []
        for root, dirs, files in os.walk(basedir):
            filestr = " ".join(files)
            for filename in files:
                if filename.split(".")[-1] in self.direct_load_formats:
                    print(f"{i}: Loading  {filename}")
                    model_path = Filename.fromOsSpecific(os.path.join(root, filename))
                    if i == 0:
                        scene = self.scene = self.loader.loadModel(model_path)
                        self.scene.reparentTo(self.render)
                    else:
                        scene = self.loader.loadModel(
                            model_path, callback=self.async_model_loaders
                        )
                    i += 1

            if i > 1:
                break
        print("Waiting for scene0 to load")
        try:
            bounds = self.render.getBounds()
            cam_pos = bounds.getCenter()
            cam_pos[1] -= 100
        except:
            cam_pos = Vec3(391192, -144.214, 5.81982e06)

        self.cam.setPos(cam_pos)
        print("*" * 33, cam_pos)
        # print(self.cam.getPos(scene))
        print("Done!")
        # CamRotate(self)

        # self.define_keymaps()

        # self.updateTask = taskMgr.add(self.update, "update")

        # self.view = taskMgr.add(self.viewTask,"view")

    def gui(self):
        ar = self.getAspectRatio()
        myFrame = DirectFrame(
            frameColor=(255, 0, 0, 1), frameSize=(-0.1, 0.1, -0.1, 0.1), pos=(0, -1, 0)
        )
        split = DirectGridSizer(numRows=2, parent=myFrame)
        zib = DirectButton(
            text="+",
            command=self.zoom,
            extraArgs=[15],
            borderWidth=(0.05, 0.05),
            parent=split,
        )
        split.addItem(zib, 0, 0)

        # # pos =(0.9*ar,0,-0.8),scale=0.15,pad = (0.1,0.1) )
        # # frameSize = (0.9*ar,0.9*ar + 0.2,-0.9,-0.8) )

        # zob = DirectButton(text='-',command=self.zoom,extraArgs=[-15],borderWidth=(0.05,0.05),parent=myFrame )
        # # pos =(0.9*ar,0,-0.9),scale=0.15,pad = (0.1,0.1) )

    def viewTask(self, task):
        if not base.mouseWatcherNode.hasMouse():
            return task.cont
        if self.keyMap["rotate"]:

            # print(self.cam.getHpr())
            mpos = base.mouseWatcherNode.getMouse()

            cursor = base.win.getPointer(0)
            mouseX = cursor.getX()
            mouseY = cursor.getY()
            if self.viewTaskgetMousePos:
                self.cursorPos = int(mouseX), int(mouseY)
                self.viewTaskgetMousePos = False
                self.props.setCursorHidden(True)
                base.win.requestProperties(self.props)
            moveX = self.cursorPos[0] - mouseX
            moveY = self.cursorPos[1] - mouseY

            self.cursorPos = int(mouseX), int(mouseY)
            # base.win.movePointer(0, *self.cursorPos)

            multiplier = -1

            # newPitch = Quat()
            # newPitch.setFromAxisAngle(moveY * multiplier, Vec3(1, 0, 0))
            newRot = Quat()
            newRot.setFromAxisAngle(moveX * multiplier, Vec3(0, 1, 0))

            self.cam.setQuat(self.cam.getQuat(render) * newRot)
            hpr = self.cam.getHpr()
            # hpr[2]+=moveX*multiplier
            hpr[0] += moveY * multiplier
            self.cam.setHpr(hpr)
        else:
            self.viewTaskgetMousePos = True

        return task.cont

    def zoom(self, val=15):
        cam_pos = self.cam.getPos()
        cam_pos[1] += val
        self.cam.setPos(cam_pos)

    def getMousePos(self):
        if base.mouseWatcherNode.hasMouse():
            self.mouse_x = base.mouseWatcherNode.getMouseX()
            self.mouse_y = base.mouseWatcherNode.getMouseY()
        return self.mouse_x, self.mouse_y

    def update(self, task):
        # Get the amount of time since the last update
        dt = globalClock.getDt()

        # If any movement keys are pressed, use the above time
        # to calculate how far to move the character, and apply that.
        x, y = self.getMousePos()
        # print(x,y)
        cam_pos = self.cam.getPos()
        v = 30.0
        if self.keyMap["up"]:
            cam_pos[2] += v * dt

        if self.keyMap["down"]:
            cam_pos[2] -= v * dt

        if self.keyMap["left"]:
            cam_pos[0] -= v * dt

        if self.keyMap["right"]:
            cam_pos[0] += v * dt
        # if self.keyMap["zoomin"]:
        #     cam_pos[1]+=v*dt
        self.cam.setPos(cam_pos)
        if self.keyMap["shoot"]:
            print("Zap!")

        return task.cont

    def updateKeyMap(self, controlName, controlState):
        self.keyMap[controlName] = controlState
        print(controlName, "set to", controlState)

    def models_converter(self, basedir):
        for root, dirs, files in os.walk(basedir):
            filestr = " ".join(files)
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
        convert_extension_criteria = False
        for dotextension in self.convert_formats:
            if filename.split(".")[-1].lower() == dotextension:
                for ddotextension in self.direct_load_formats:
                    if filename[:-3] + ddotextension in files:
                        return False
                return True
        return False

    def define_keymaps(self):
        self.accept("w", self.updateKeyMap, ["up", True])
        self.accept("w-up", self.updateKeyMap, ["up", False])
        self.accept("s", self.updateKeyMap, ["down", True])
        self.accept("s-up", self.updateKeyMap, ["down", False])
        self.accept("a", self.updateKeyMap, ["left", True])
        self.accept("a-up", self.updateKeyMap, ["left", False])
        self.accept("d", self.updateKeyMap, ["right", True])
        self.accept("d-up", self.updateKeyMap, ["right", False])
        self.accept("mouse1", self.updateKeyMap, ["shoot", True])
        self.accept("mouse1-up", self.updateKeyMap, ["shoot", False])
        self.accept("wheel_up", self.zoom, [15])
        self.accept("wheel_down", self.zoom, [-15])
        self.accept("mouse2", self.updateKeyMap, ["rotate", True])
        self.accept("mouse2-up", self.updateKeyMap, ["rotate", False])

    def async_model_loaders(self, scene):
        print(f"Async Loaded {scene}")
        scene.reparentTo(self.render)


app = MyApp()
app.run()
