import panda3d.core
from direct.fsm.FSM import FSM
from direct.task import TaskManagerGlobal
from OutdoorEnv.camera_controllers import OrbitalController


class MainFSM(FSM):
    # def __init__(self,panda_app):
    #     super(FSM,self).__init__()
    #     self.panda_app = panda_app

    def enterZedCamControl(self, camera):
        from hardware import zed2

        self.camera = camera
        self.zed_cam = zed2.CamConnector()
        self.zed_cam_quart = None
        self.zed_cam_translation = None
        TaskManagerGlobal.taskMgr.add(self.zed_cam_follow_task, "zed_cam_follow")

    def exitZedCamControl(self):
        print("Exiting Zed Cam Control")
        self.zed_cam.free()
        TaskManagerGlobal.taskMgr.remove("zed_cam_follow")

    def enterDedicatedSpatialMapping(self):
        if len(TaskManagerGlobal.taskMgr.getTasksNamed("spatial_mapping")) == 0:
            TaskManagerGlobal.taskMgr.add(self.spatial_mapping_task, "spatial_mapping")
            self.spatial_mapping_started = False
        else:
            print("Spatial Mapping Already Running")

    def exitDedicatedSpatialMapping(self):
        print("Exiting Dedicated Spatial Mapper")

    def enterOrbitalCamControl(self, panda_app):
        self.orbital_controller = OrbitalController(panda_app, panda_app.camera)

    def exitOrbitalCamControl(self):
        print("Exiting Orbital Cam Controller")

    def spatial_mapping_task(self, task):
        from spatial_mapping import zed2_mapping

        if not self.spatial_mapping_started:
            self.spatial_mapper = zed2_mapping.DedicatedSpatialMapper()
            self.spatial_mapper.init_viewer()
            self.spatial_mapping_started = True
        if self.spatial_mapper.continue_loop():

            self.spatial_mapper.run()
            return task.cont
        else:
            print("Freed Spatial Mapper")
            self.spatial_mapper.free()
            self.spatial_mapping_started = False

            return task.done

    def zed_cam_follow_task(self, task):
        if self.zed_cam.request_frame_update():

            self.zed_cam_translation, self.zed_cam_quart = self.zed_cam.get_cam_pose()
            self.zed_cam_translation *= 10
            self.camera.setPos(*self.zed_cam_translation)
            plquat = panda3d.core.LQuaternion(*self.zed_cam_quart)
            self.camera.setQuat(plquat)
        return task.cont
