from panda3d.core import loadPrcFile, loadPrcFileData

loadPrcFile("config/Config.prc")
from direct.showbase.ShowBase import ShowBase
from panda3d.core import *
import time
from math import pi, sin, cos, sqrt
import numpy as np
from direct.interval.LerpInterval import LerpPosInterval, LerpHprInterval
from panda3d.direct import SmoothMover
from GUI.gui import zoomApp


class testClass(ShowBase):
    def __init__(self):
        ShowBase.__init__(self)
        zoom_kivy = zoomApp(self)
        zoom_kivy.run()

        self.time = None
        model = self.model = self.loader.loadModel("models/teapot")
        model = self.model = self.loader.loadModel("data/3dmesh/OBJ_1/export.glb")

        model.reparentTo(self.render)
        # self.camera.setPos(10,0,0)

        # model.setPos(10,0,0)
        self.cam_pivot = cam_pivot = self.render.attach_new_node("cam_pivot")
        self.camera.reparentTo(cam_pivot)
        try:
            bounds = self.render.getBounds()
            cam_pos = bounds.getCenter()
            cam_pos[1] -= 100
        except:
            cam_pos = Vec3(391192, -144.214, 5.81982e06)

        # self.cam.setPos(cam_pos)
        # cam_pivot.setPos(10,0,0)
        # cam_pos = Vec3(391192, 0, 5.81982e+06)

        cam_pivot.setPos(cam_pos)
        self.camera.setPos(10, -100, 10)
        # self.camera.setP(40)
        self.camera.lookAt(0, 0, 0)
        # dlight = DirectionalLight('my dlight')
        # dlnp = self.render.attachNewNode(dlight)
        # plight =PointLight('plight')
        # plight.setColor((0.2, 0.2, 0.2, 1))
        # plnp = render.attachNewNode(plight)
        # plnp.setPos(0, 0, 0)
        # render.setLight(plnp)
        self.axis = axis = P3DCreateAxes(lineThickness=5, axrange=100.0)
        # axis.reparentTo(self.cam_pivot)

        self.disableMouse()
        # self.taskMgr.doMethodLater(1/60,self.camControl,'print')
        self.dx, self.dy = 0, 0
        self.x, self.y = None, None
        self.taskMgr.add(self.camControl)

        self.myTraverser = CollisionTraverser()

        # self.myHandler = CollisionHandlerEvent()

        self.myHandler = CollisionHandlerQueue()

        pickerNode = CollisionNode("mouseRay")
        pickerNP = self.camera.attachNewNode(pickerNode)
        pickerNode.setFromCollideMask(GeomNode.getDefaultCollideMask())
        self.pickerRay = CollisionRay()
        pickerNode.addSolid(self.pickerRay)
        self.myTraverser.addCollider(pickerNP, self.myHandler)

        self.wheel_pressed = False
        self.change_pivot = True
        self.pivot_found = False
        self.accept("mouse2", self.wheel_down)
        self.accept("mouse2-up", self.wheel_up)

        self.left_mouse = False
        self.accept("mouse1", self.left_mouse_click)
        self.accept("mouse1-up", self.left_mouse_up)

        self.accept("wheel_up", self.zoomIntoOrigin, [-15])
        self.accept("wheel_down", self.zoomIntoOrigin, [15])

        self.smooth_mover = SmoothMover()
        self.smooth_mover.setDelay(1)
        # self.smooth_mover.setPredictionMode(1)
        self.smooth_mover.setSmoothMode(1)

        self.dummycamnode = self.render.attach_new_node("dummycamnode")

        print("Done")

    def left_mouse_click(self):
        self.left_mouse = True
        if self.mouseWatcherNode.hasMouse():
            self.x, self.y = self.mouseWatcherNode.getMouse()

    def left_mouse_up(self):
        self.left_mouse = False

    def wheel_down(self):
        self.wheel_pressed = True
        if self.mouseWatcherNode.hasMouse():
            self.x, self.y = self.mouseWatcherNode.getMouse()
            self.cam_pivot_ref_hpr = self.cam_pivot.getHpr()
            self.cam_pivot_ref_pos = self.cam_pivot.getPos()
            X, Y, Z = self.camera.getPos()
            R = sqrt(X ** 2 + Y ** 2 + Z ** 2)
            r = sqrt(X ** 2 + Z ** 2)

            phi = np.arctan2(Z, X)

            self.camera_ref_alpha = np.arctan2(Y, r)

    def wheel_up(self):
        self.wheel_pressed = False
        self.change_pivot = True
        self.pivot_found = False

    def camRayTracer(self, x=0.0, y=0.0):

        # print(mpos)
        self.pickerRay.setFromLens(self.cam.node(), x, y)

        self.myTraverser.traverse(self.render)
        # Assume for simplicity's sake that myHandler is a CollisionHandlerQueue.
        if self.myHandler.getNumEntries() > 0:
            # This is so we get the closest object
            self.myHandler.sortEntries()

            pickedObj = self.myHandler.getEntry(0).getIntoNodePath()
            position = self.myHandler.getEntry(0).getSurfacePoint(self.render)
            # print(position)
            return position
        else:
            # print('None found')
            return None

    def setDummyCamNode(self):
        dummycamnode = self.dummycamnode
        dummycamnode.setPos(self.cam_pivot.getPos())
        dummycamnode.setR(self.camera.getR(self.render))
        dummycamnode.setH(self.cam_pivot.getH())
        dummycamnode.setP(self.cam_pivot.getP())

    def moveCamX(self, dx):
        self.setDummyCamNode()
        self.cam_pivot.setX(self.dummycamnode, dx)

    def moveCamY(self, dy):
        self.setDummyCamNode()
        self.cam_pivot.setY(self.dummycamnode, dy)

    def moveCamZ(self, dz):
        self.setDummyCamNode()
        self.cam_pivot.setZ(self.dummycamnode, dz)

    def zoomIntoOrigin(self, dR):
        X, Y, Z = self.camera.getPos()
        R = sqrt(X ** 2 + Y ** 2 + Z ** 2)
        newR = R + dR
        if newR <= 10:
            newR = 10
        Rratio = newR / R
        X = X * Rratio
        Y = Y * Rratio
        Z = Z * Rratio
        self.camera.setPos(X, Y, Z)

    def camControl(self, task):

        if self.mouseWatcherNode.hasMouse():
            avgFrameRate = globalClock.getAverageFrameRate()
            if avgFrameRate == 0:
                avgFrameRate = 60
            dt = 1 / avgFrameRate
            # self.axis.setPos(self.cam_pivot.getPos())
            x, y = self.mouseWatcherNode.getMouse()
            sens = 200
            sens_move = self.camera.getY()
            if self.x is not None:
                # dt = globalClock.dt
                dx, dy = (x - self.x) * sens, (y - self.y) * sens
                dx_move, dy_move = (x - self.x_delta) * sens_move, (
                    y - self.y_delta
                ) * sens_move

            else:
                dx, dy = 0, 0
                dx_move, dy_move = 0, 0
            self.x_delta = x
            self.y_delta = y
            self.smooth_mover.setX(dx)
            self.smooth_mover.setY(dy)
            self.smooth_mover.setTimestamp(globalClock.getFrameTime())
            self.smooth_mover.markPosition()
            self.smooth_mover.computeSmoothPosition()
            # dx,dy,_ = self.smooth_mover.getSmoothPos()
            # dx = (self.dx + dx)/2
            # dy = (self.dy + dy) / 2
            self.dx = dx
            self.dy = dy

            if self.left_mouse:
                self.moveCamX(dx_move)
                self.moveCamZ(dy_move)

            if self.wheel_pressed:
                if self.change_pivot:
                    self.change_pivot = False

                    pos = self.camRayTracer(x, y)

                    # self.cam_pivot.setH(self.cam_pivot.getH()-1)
                    if pos is not None:
                        # pos[1]=0
                        self.cam_pivot.setPos(pos)
                        self.pivot_found = True

                # ground_pos = self.camRayTracer(0.,0.)
                # if ground_pos is  None:
                #     ground_pos = 0
                # else:
                #     ground_pos = ground_pos[1]
                # print(ground_pos)
                # if abs(dx)>abs(dy):

                newcamHPR = self.cam_pivot_ref_hpr + Vec3(0, 0, dx)
                lint = LerpHprInterval(
                    self.cam_pivot, dt, newcamHPR
                )  # ,blendType='easeInOut')
                lint.start()
                # if self.time is not None:
                #     dt = task.time - self.time
                # else:
                #     dt = 0
                # self.time = task.time
                # new_angle = self.cam_pivot_ref_hpr[2] + dx
                # self.smooth_mover.setR(new_angle)

                # self.cam_pivot.setR(new_angle)

                # else:
                X, Y, Z = self.camera.getPos()
                pitchDeg = dy
                pitchRad = pitchDeg * (pi / 180)
                R = sqrt(X ** 2 + Y ** 2 + Z ** 2)
                r = sqrt(X ** 2 + Z ** 2)

                phi = np.arctan2(Z, X)

                currangle = np.arctan2(Y, r)

                newangle = self.camera_ref_alpha + pitchRad

                print(self.camera_ref_alpha * 180 / pi, newangle * 180 / pi, pitchDeg)
                if newangle * 180 / pi < -90:
                    newangle = -90 * pi / 180
                if newangle > 0:
                    newangle = 0

                r = R * np.cos(newangle)
                Y = R * np.sin(newangle)
                X = r * np.cos(phi)
                Z = r * np.sin(phi)

                self.camera.setPos(X, Y, Z)

                self.camera.lookAt(self.cam_pivot)
                self.camera.setR(-120)

            # self.x = x
            # self.y = y

        # self.cam.setP(self.cam.getP()+2)

        # print("Camera HPR: ",self.cam.getHpr())
        # print("Camera Pos:",self.cam.getPos())
        # print("Model Pos:",self.model.getPos())

        # time.sleep(2)
        # print('_'*66)
        return task.again


def P3DCreateAxes(lineThickness=1, axrange=10.0):

    ls = LineSegs()
    ls.setThickness(lineThickness)

    # X axis
    ls.setColor(255, 0.0, 0.0, 1.0)
    ls.moveTo(0.0, 0.0, 0.0)
    ls.drawTo(axrange, 0.0, 0.0)

    # Y axis
    ls.setColor(0.0, 1.0, 0.0, 1.0)
    ls.moveTo(0.0, -axrange, 0.0)
    ls.drawTo(0.0, axrange, 0.0)

    # Z axis
    ls.setColor(0.0, 0.0, 1.0, 1.0)
    ls.moveTo(0.0, 0.0, 0.0)
    ls.drawTo(0.0, 0.0, axrange)

    node = ls.create()
    return NodePath(node)


app = testClass()
app.run()
