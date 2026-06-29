from panda3d.core import *
from math import cos, sin, atan2, acos, sqrt
from direct.showbase import DirectObject
from panda3d.bullet import BulletWorld,BulletSphereShape,BulletRigidBodyNode,BulletConvexHullShape
class CamRotate(DirectObject.DirectObject):
    def __init__(self,gameApp):
        self.render=gameApp.render
        self.cam = gameApp.cam
        self.gameApp = gameApp
        self.taskMgr = gameApp.taskMgr
        self.mouseWatcherNode = gameApp.mouseWatcherNode
        self.world = BulletWorld()
        self.world.setGravity(0,0,0)
        bounds = self.gameApp.scene.getBounds()
        print(bounds)
        geomNodes = self.gameApp.scene.findAllMatches('**/+GeomNode')
        geomNode = geomNodes.getPath(0).node()
        geom = geomNode.getGeom(0)
        # shape = BulletSphereShape(bounds.getRadius())


        # np = self.render.attachNewNode(node)
        # np.setPos(bounds.getCenter())
        shape3 = BulletConvexHullShape()
        shape3.addGeom(geom)
        node = BulletRigidBodyNode('Ground')
        node.addShape(shape3)

        self.world.attachRigidBody(node)
        

        
        # point = PointLight('Point Light')
        # point.set_color((1, 1, 1, 1))
        # point = render.attachNewNode(point)
        # point.reparentTo(self.model)
        # self.render.setLight(point)
        # point.setPos((10, 0, 0))
        # point.lookAt((0, 0, 0))
        self.setup_view()
        # self.setupColl()
    def setup_view(self):
        """Disable the mouse and set up mouse-view functions"""
        self.gameApp.disableMouse()    
        # Define camera parameters
        ## Camera angles
        self.camHorAng = 40
        self.camVerAng = 30
        self.gameApp.camLens.setFov(self.camHorAng, self.camVerAng)
        ## Near/Far plane
        self.camNear = 1    
        self.gameApp.camLens.setNear(self.camNear)
        self.camFar = 10000
        self.gameApp.camLens.setFar(self.camFar)
        ## Camera pivot
        self.camPivot = self.render.attach_new_node("cam_pivot")
        self.cam.reparent_to(self.camPivot)
        self.cam.set_y(-100.)
        ## Camera step for changes
        self.camSpeed = .05
        self.camZoomStep = 5

        # Set up camera zoom
        self.accept('wheel_up', self.zoom_in)
        self.accept('wheel_down', self.zoom_out)
        
        # Set up camera rotation    
        self.accept('mouse2', self.wheel_down)
        self.accept('mouse2-up', self.wheel_up)
        self.lastMousePos = None
        self.wheel_pressed = False
        self.taskMgr.add(self.rotate_view, 'Rotate Camera View')
    def setupColl(self):
        self.myTraverser = CollisionTraverser()
        
        # self.myHandler = CollisionHandlerEvent()

        self.myHandler = CollisionHandlerFloor()
        
        pickerNode = CollisionNode('mouseRay')
        pickerNP = camera.attachNewNode(pickerNode)
        pickerNode.setFromCollideMask(GeomNode.getDefaultCollideMask())
        self.pickerRay = CollisionRay()
        pickerNode.addSolid(self.pickerRay)
        self.myTraverser.addCollider(pickerNP, self.myHandler)
    # Functions for camera zoom
    def zoom_out(self):
        """Translate the camera along its local y axis to zoom out the view"""
        self.view_changed = True
        self.cam.set_y(self.cam, -self.camZoomStep)

    def zoom_in(self):
        """Translate the camera along its local y axis to zoom in the view"""
        self.view_changed = True
        self.cam.set_y(self.cam, self.camZoomStep)
        # In case we get past the camera pivot, we look at it again
#        if (newCamPos-camPos).length() >= (self.camPivot-camPos).length():
#            self.cam.lookAt(self.camPivot)

    # Functions for camera rotation
    def wheel_down(self):
        self.wheel_pressed = True
        self.lastMousePos = None



    def wheel_up(self):
        self.wheel_pressed = False
        self.lastMousePos = None

    def rotate_view(self, task):
        camera = self.cam
        dt = globalClock.getDt()
        self.world.doPhysics(dt)
        
        if self.gameApp.mouseWatcherNode.hasMouse():
            pMouse = self.gameApp.mouseWatcherNode.getMouse()
            print(pMouse)
            pFrom = Point3()
            pTo = Point3()  
            self.gameApp.camLens.extrude(pMouse, pFrom, pTo)
            print(pFrom,pTo)

            # Transform to global coordinates
            pFrom = self.render.getRelativePoint(self.cam, pFrom)
            pTo = self.render.getRelativePoint(self.cam, pTo)
            result = self.world.rayTestClosest(pFrom, pTo)
            print(pFrom,pTo)

            print(result.getNode())
            print(result.hasHit())
            print(result.getHitPos())
            print(result.getHitNormal())
        
            # print(result.getHit
            
        if self.wheel_pressed and self.mouseWatcherNode.hasMouse():
            mouse_pos = self.mouseWatcherNode.getMouse()
            if self.lastMousePos is None:
                self.lastMousePos = Point2(mouse_pos)
            else:
                d_heading, d_pitch = (mouse_pos - self.lastMousePos) * 100.
                pivot = self.camPivot
                pivot.set_hpr(pivot.get_h() - d_heading, pivot.get_p() + d_pitch, 0.)
                self.view_changed = True
                self.lastMousePos = Point2(mouse_pos)
        return task.again

