import numpy as np
import math
import panda3d.core
from direct.interval.LerpInterval import LerpHprInterval, LerpPosInterval


class OrbitalController:
    def __init__(self, panda_app, camera):
        self.panda_app = panda_app
        self.camera = camera
        self.cameraSetup()
        self.setupKeyActivityMonitor()
        self.pickerRaySetup()
        # self.setupCamCollisions()
        self.startCameraControl()
        # if panda_app.modelsOrientationY == 1:

        self.max_zoom = 10

    def startCameraControl(self):
        self.panda_app.disableMouse()
        self.dx, self.dy = 0, 0
        self.x, self.y = None, None
        self.dummycamnode = self.panda_app.render.attach_new_node("dummycamnode")
        self.panda_app.taskMgr.add(self.camControl, "cam_control")

        ###
        # self.setDummyCamNode()

    def cameraSetup(self):
        self.cam_pivot = cam_pivot = self.panda_app.render.attach_new_node("cam_pivot")
        self.camera.reparentTo(cam_pivot)

        # for outdoor model center
        bounds = self.panda_app.models[0].getBounds()
        cam_pos = bounds.getCenter()

        # for custom starting position
        cam_pos = (-367, 77, 8)
        # cam_pivot.setPos(self.panda_app.models_node, cam_pos)
        cam_pivot.setPos(cam_pos)
        # cam_pivot.setR(11.25)
        # utils.ThreeAxisGrid().create().reparentTo(cam_pivot)

        # self.camera.setPos(0, 10, 100)
        # ##
        self.camera.setPos(0, 0.1, 1)
        self.camera.setHpr(0, 75, 0)
        # self.camera.setH(self.camera, 50)
        # self.camera.setR(self.camera, -20)

        # ##
        # self.camera.lookAt(0, 0, 0)

    def setupKeyActivityMonitor(self):
        self.wheel_pressed = False
        self.change_pivot = True
        self.pivot_found = False
        self.panda_app.accept("mouse2", self.wheel_down)
        self.panda_app.accept("mouse2-up", self.wheel_up)

        self.left_mouse = False
        self.panda_app.accept("mouse1", self.left_mouse_click)
        self.panda_app.accept("mouse1-up", self.left_mouse_up)

        self.panda_app.accept("wheel_up", self.zoomIntoOrigin, [-15])
        self.panda_app.accept("wheel_down", self.zoomIntoOrigin, [15])

    def left_mouse_up(self):
        self.left_mouse = False

    def left_mouse_click(self):
        self.left_mouse = True
        if self.panda_app.mouseWatcherNode.hasMouse():
            self.x, self.y = self.panda_app.mouseWatcherNode.getMouse()

    def wheel_down(self):
        self.wheel_pressed = True
        if self.panda_app.mouseWatcherNode.hasMouse():
            self.x, self.y = self.panda_app.mouseWatcherNode.getMouse()
            self.cam_pivot_ref_hpr = self.cam_pivot.getHpr()
            self.cam_pivot_ref_pos = self.cam_pivot.getPos()
            X, Y, Z = self.camera.getPos()

            # R = sqrt(X ** 2 + Y ** 2 + Z ** 2)
            r = math.sqrt(X ** 2 + Z ** 2)

            # phi = np.arctan2(Z, X)
            print(self.cam_pivot_ref_pos)

            self.camera_ref_alpha = np.arctan2(Y, r)

    def wheel_up(self):
        self.wheel_pressed = False
        self.change_pivot = True
        self.pivot_found = False

    def moveCamX(self, dx):
        self.setDummyCamNode()
        self.cam_pivot.setX(self.dummycamnode, dx)

    def moveCamY(self, dy):
        self.setDummyCamNode()
        self.cam_pivot.setY(self.dummycamnode, dy)

    def moveCamZ(self, dz):
        self.setDummyCamNode()
        self.cam_pivot.setZ(self.dummycamnode, dz)

    def setDummyCamNode(self):
        dummycamnode = self.dummycamnode
        dummycamnode.setPos(self.cam_pivot.getPos())
        dummycamnode.setR(self.camera.getR(self.panda_app.render))
        dummycamnode.setH(self.cam_pivot.getH())
        dummycamnode.setP(self.cam_pivot.getP())

    def zoomIntoOrigin(self, dR):
        X, Y, Z = self.camera.getPos()
        R = math.sqrt(X ** 2 + Y ** 2 + Z ** 2)
        newR = R + dR
        if newR <= self.max_zoom:
            newR = self.max_zoom
        Rratio = newR / R
        X = X * Rratio
        Y = Y * Rratio
        Z = Z * Rratio
        self.camera.setPos(X, Y, Z)

    def pickerRaySetup(self):
        self.myTraverser = panda3d.core.CollisionTraverser()

        self.myHandler = panda3d.core.CollisionHandlerQueue()

        pickerNode = panda3d.core.CollisionNode("mouseRay")
        self.pickerNP = self.camera.attachNewNode(pickerNode)
        pickerNode.setFromCollideMask(panda3d.core.GeomNode.getDefaultCollideMask())
        self.pickerRay = panda3d.core.CollisionRay()
        pickerNode.addSolid(self.pickerRay)
        self.myTraverser.addCollider(self.pickerNP, self.myHandler)

    def setupCamCollisions(self):
        collisionHandler = panda3d.core.CollisionHandlerPusher()
        traverser = panda3d.core.CollisionTraverser("cam-coll-traverser")
        self.cTrav = traverser
        self.collisionHandler = collisionHandler
        self.collideMask = panda3d.core.BitMask32(0x10)
        # setup collisions
        nearDist = self.panda_app.cam.node().getLens().getNear()
        # Create a collision node for this camera.
        # and attach it to the camera.
        self.collisionNP = self.camera.attachNewNode(
            panda3d.core.CollisionNode("firstPersonCamera")
        )
        # Attach a collision sphere solid to the collision node.
        self.collisionNP.node().addSolid(
            panda3d.core.CollisionSphere(0, 0, 0, nearDist * 2)
        )
        #            self.collisionNP.show()
        # set collition with all visible geometry
        self.collisionNP.node().setFromCollideMask(
            panda3d.core.GeomNode.getDefaultCollideMask()
        )
        # add to collisionHandler (Pusher)
        self.collisionHandler.addCollider(self.collisionNP, self.camera)
        # add camera to collision system
        self.cTrav.addCollider(self.collisionNP, self.collisionHandler)
        self.panda_app.cTrav = self.cTrav

    def camRayTracer(self, x=0.0, y=0.0):

        # print(mpos)
        self.pickerRay.setFromLens(self.panda_app.cam.node(), x, y)

        self.myTraverser.traverse(self.panda_app.render)
        # Assume for simplicity's sake that myHandler is a CollisionHandlerQueue.
        if self.myHandler.getNumEntries() > 0:
            # This is so we get the closest object
            self.myHandler.sortEntries()

            # pickedObj = self.myHandler.getEntry(0).getIntoNodePath()
            position = self.myHandler.getEntry(0).getSurfacePoint(self.panda_app.render)
            # print(position)
            return position
        else:
            # print('None found')
            return None

    def camControl(self, task):

        if self.panda_app.mouseWatcherNode.hasMouse():
            avgFrameRate = globalClock.getAverageFrameRate()  # noqa
            if avgFrameRate == 0:
                avgFrameRate = 60
            dt = 1 / avgFrameRate
            x, y = self.panda_app.mouseWatcherNode.getMouse()
            sens = 200
            sens_move = self.camera.getY()
            if self.panda_app.modelsOrientationY == 1:
                sens_move = -sens_move
            if self.x is not None:

                dx, dy = (x - self.x) * sens, (y - self.y) * sens
                dx_move, dy_move = (x - self.x_delta) * sens_move, (
                    y - self.y_delta
                ) * sens_move

            else:
                dx, dy = 0, 0
                dx_move, dy_move = 0, 0
            dy = -dy  # axis correction
            self.x_delta = x
            self.y_delta = y

            self.dx = dx
            self.dy = dy

            if self.left_mouse:
                self.moveCamX(dx_move)
                self.moveCamY(dy_move)

            if self.wheel_pressed:
                if self.change_pivot:
                    self.change_pivot = False
                    pos = self.camRayTracer(x, y)

                    # self.cam_pivot.setH(self.cam_pivot.getH()-1)
                    if pos is not None:
                        cam_pos = self.camera.getPos(self.panda_app.render)
                        cam_hpr = self.camera.getHpr(self.panda_app.render)
                        # self.cam_pivot.setPos(pos)
                        cam_pivot_pos = self.cam_pivot.getPos()
                        dist = np.linalg.norm(cam_pivot_pos - pos)
                        duration = dist / 50
                        duration = np.clip(duration, 0, 0.5)
                        LerpPosInterval(
                            self.cam_pivot, duration=duration, pos=pos
                        ).start()
                        self.camera.setPos(self.panda_app.render, cam_pos)
                        self.camera.setHpr(self.panda_app.render, cam_hpr)
                        self.pivot_found = True

                # ground_pos = self.camRayTracer(0.,0.)
                # if ground_pos is  None:
                #     ground_pos = 0
                # else:
                #     ground_pos = ground_pos[1]
                # print(ground_pos)
                # if abs(dx)>abs(dy):

                newcamHPR = self.cam_pivot_ref_hpr + panda3d.core.Vec3(0, 0, dx)
                lint = LerpHprInterval(
                    self.cam_pivot, dt * 5, newcamHPR, blendType="easeOut"
                )  # ,blendType='easeInOut')
                lint.start()

                X, Y, Z = self.camera.getPos()
                pitchDeg = dy
                pitchRad = pitchDeg * (np.pi / 180)
                R = math.sqrt(X ** 2 + Y ** 2 + Z ** 2)
                r = math.sqrt(X ** 2 + Z ** 2)

                phi = np.arctan2(Z, X)

                # currangle = np.arctan2(Y, r)

                camera_target_alpha = self.camera_ref_alpha + pitchRad

                # print(self.camera_ref_alpha*180/pi,newangle*180/pi,pitchDeg)
                if camera_target_alpha * 180 / np.pi < -90:
                    camera_target_alpha = -90 * np.pi / 180
                if camera_target_alpha > 0:
                    camera_target_alpha = 0

                r = R * np.cos(camera_target_alpha)
                Y = R * np.sin(camera_target_alpha)
                X = r * np.cos(phi)
                Z = r * np.sin(phi)
                # LerpPosInterval(self.camera,duration=dt*100,pos=(X, Y, Z))
                self.camera.setPos(X, Y, Z)

                self.camera.lookAt(self.cam_pivot)
                # self.camera.setR(90 - camera_target_alpha * 180 / np.pi)

        return task.again
